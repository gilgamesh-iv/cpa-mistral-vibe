package main

import (
	"bytes"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"io"
	"strings"
)

// Request-side fixes for Mistral, applied via the RequestInterceptor capability
// so users don't need host payload rules. STRICTLY scoped to this plugin's
// Mistral models: codex and other providers must not be touched (they rely on
// the developer role and accept reasoning_effort "medium", which Mistral does
// not).
//
//   - developer role        -> system        (Mistral rejects "developer")
//   - reasoning_effort medium -> high         (most Mistral models reject "medium")
//   - drop assistant reasoning_content         (Mistral 422s on it in history)
//   - drop store                               (Mistral rejects unknown fields)
//   - zai thinking.enabled -> reasoning_effort high (Mistral rejects thinking)
//   - inject metadata Vibe telemetry block     (billing: vibe_budget, else 402)
//   - optional, off by default: cap images per request (images.go)

type interceptRequest struct {
	ToFormat       string `json:"ToFormat"`
	Model          string `json:"Model"`
	RequestedModel string `json:"RequestedModel"`
	Body           []byte `json:"Body"`
}

// handleInterceptBefore runs before credential selection; nothing to do there.
func handleInterceptBefore(request []byte) []byte {
	return mustOK(map[string]any{})
}

// handleInterceptAfter runs after credential selection, when Body is the
// provider-bound (OpenAI chat-completions) request about to hit Mistral.
func handleInterceptAfter(request []byte) []byte {
	var req interceptRequest
	if err := json.Unmarshal(request, &req); err != nil {
		return mustOK(map[string]any{})
	}
	if !isMistralModel(req.RequestedModel) && !isMistralModel(req.Model) {
		return mustOK(map[string]any{}) // not ours: keep untouched
	}
	newBody, changed := applyRequestFixes(req.Body)
	if !changed {
		return mustOK(map[string]any{})
	}
	return mustOK(map[string]any{"Body": newBody})
}

// handleRequestNormalize is the request.normalize RPC (request_normalizer
// capability). The host runs it AFTER translating the client payload into the
// provider format, so Body is the final OpenAI chat-completions request even
// when the client spoke the Responses API (Codex). request.intercept_after
// cannot cover that case: it sees the untranslated source payload (input[]),
// so a Responses "developer" item reached Mistral and was rejected with 422.
func handleRequestNormalize(request []byte) []byte {
	var req struct {
		FromFormat string
		ToFormat   string
		Model      string
		Stream     bool
		Body       []byte
	}
	if err := json.Unmarshal(request, &req); err != nil {
		return mustOK(payloadResponse{})
	}
	if req.ToFormat != "openai" || !isMistralModel(req.Model) {
		return mustOK(payloadResponse{}) // not ours: keep untouched
	}
	newBody, changed := applyRequestFixes(req.Body)
	if !changed {
		return mustOK(payloadResponse{})
	}
	return mustOK(payloadResponse{Body: newBody})
}

// isMistralModel reports whether a model id is one this plugin serves.
func isMistralModel(model string) bool {
	m := baseModel(model)
	if m == "" {
		return false
	}
	return servesModel(m)
}

// baseModel strips CLIProxyAPI's thinking suffix, e.g. "model(high)".
func baseModel(model string) string {
	model = strings.TrimSpace(model)
	if strings.HasSuffix(model, ")") {
		if i := strings.LastIndex(model, "("); i > 0 {
			model = strings.TrimSpace(model[:i])
		}
	}
	return model
}

// applyRequestFixes rewrites an OpenAI chat-completions body in place. Returns
// (body, false) when nothing matched so the host keeps the original bytes.
// Scoping is by model-id string alone (see isMistralModel): if another
// credential serves the same Mistral model ids, those requests get the
// metadata block too.
func applyRequestFixes(payload []byte) ([]byte, bool) {
	var doc map[string]any
	dec := json.NewDecoder(bytes.NewReader(payload))
	dec.UseNumber() // keep number literals exact: >2^53 ints, 1.0
	if err := dec.Decode(&doc); err != nil {
		return nil, false
	}
	// doc == nil: a literal "null" decodes with no error, but writing to a
	// nil map panics. Second Decode: reject trailing tokens after the first
	// JSON value, matching json.Unmarshal.
	if doc == nil || dec.Decode(&struct{}{}) != io.EOF {
		return nil, false
	}
	changed := false
	if msgs, ok := doc["messages"].([]any); ok {
		for _, m := range msgs {
			mm, _ := m.(map[string]any)
			if mm == nil {
				continue
			}
			switch role, _ := mm["role"].(string); role {
			case "developer":
				mm["role"] = "system"
				changed = true
			case "assistant":
				if _, ok := mm["reasoning_content"]; ok {
					delete(mm, "reasoning_content")
					changed = true
				}
			}
		}
		if cfg := loadConfig(); cfg.StripExcessImages && stripExcessImages(msgs, cfg.MaxImages) {
			changed = true
		}
	}
	if _, ok := doc["store"]; ok {
		delete(doc, "store")
		changed = true
	}
	// Pi's zai-thinking wire shape is not a Mistral field. Remove it in every
	// case; transcribe only enabled -> high, and only when the client did not
	// already choose a reasoning_effort. Upstream zai-glm-5-3 rejects
	// reasoning_effort none/minimal (supported: low/high/max), so disabled has
	// no faithful transcription and is dropped with the field itself.
	if thinking, ok := doc["thinking"]; ok {
		_, hasReasoningEffort := doc["reasoning_effort"]
		delete(doc, "thinking")
		changed = true
		if obj, ok := thinking.(map[string]any); ok && !hasReasoningEffort {
			if typ, _ := obj["type"].(string); typ == "enabled" {
				doc["reasoning_effort"] = "high"
			}
		}
	}
	if eff, _ := doc["reasoning_effort"].(string); eff == "medium" {
		doc["reasoning_effort"] = "high"
		changed = true
	}
	// Responses-API source payload (Codex): reasoning.effort is read by the
	// host's thinking pipeline, which applies it AFTER request.normalize, so it
	// must be rewritten here in the untranslated body (request.intercept_after).
	if r, ok := doc["reasoning"].(map[string]any); ok {
		if eff, _ := r["effort"].(string); eff == "medium" {
			r["effort"] = "high"
			changed = true
		}
	}
	// Responses-API input items: developer -> system, mirroring messages[].
	if items, ok := doc["input"].([]any); ok {
		for _, it := range items {
			if m, _ := it.(map[string]any); m != nil {
				if role, _ := m["role"].(string); role == "developer" {
					m["role"] = "system"
					changed = true
				}
			}
		}
	}
	// Mistral bills api_budget (402 once exhausted) unless the body carries
	// the Vibe telemetry block. Merge it so client-supplied metadata keys
	// survive but the billing routing keys always win; a metadata field that
	// is not a JSON object is replaced entirely.
	meta, _ := doc["metadata"].(map[string]any)
	if meta == nil {
		meta = map[string]any{}
		doc["metadata"] = meta
		changed = true
	}
	for k, v := range vibeMetadata() {
		if meta[k] != v {
			meta[k] = v
			changed = true
		}
	}
	if !changed {
		return nil, false
	}
	out, err := json.Marshal(doc)
	if err != nil {
		return nil, false
	}
	return out, true
}

// vibeSessionID mimics a vibe CLI session: one uuid per plugin process.
var vibeSessionID = newUUID()

// vibeMetadata is the exact telemetry block a Vibe client sends; proven live
// to route billing to vibe_budget (200 + usage delta) instead of api_budget.
func vibeMetadata() map[string]any {
	return map[string]any{
		"agent_entrypoint": "programmatic",
		"client_name":      "vibe_programmatic",
		"call_source":      "vibe_code",
		"call_type":        "main_call",
		"host_kind":        "local",
		"user_plan":        "individual",
		"session_id":       vibeSessionID,
		"version":          "3.1.3",
	}
}

// newUUID returns a random v4 uuid, stdlib only.
func newUUID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = b[6]&0x0f | 0x40
	b[8] = b[8]&0x3f | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", b[:4], b[4:6], b[6:8], b[8:10], b[10:])
}
