package main

import (
	"encoding/json"
	"regexp"
	"strings"
	"testing"
)

// metadataIn returns the metadata object of a rewritten body, failing the
// test when it is missing or not a JSON object.
func metadataIn(t *testing.T, body []byte) map[string]any {
	t.Helper()
	var doc map[string]any
	if err := json.Unmarshal(body, &doc); err != nil {
		t.Fatal(err)
	}
	meta, ok := doc["metadata"].(map[string]any)
	if !ok {
		t.Fatalf("body has no metadata object: %s", body)
	}
	return meta
}

func TestVibeMetadataInjected(t *testing.T) {
	body := []byte(`{"model":"mistral-large-latest","messages":[{"role":"user","content":"hi"}]}`)
	out, changed := applyRequestFixes(body)
	if !changed {
		t.Fatal("a body without metadata should change")
	}
	want := map[string]string{
		"agent_entrypoint": "programmatic",
		"client_name":      "vibe_programmatic",
		"call_source":      "vibe_code",
		"call_type":        "main_call",
		"host_kind":        "local",
		"user_plan":        "individual",
		"version":          "3.1.3",
	}
	meta := metadataIn(t, out)
	for k, v := range want {
		if meta[k] != v {
			t.Errorf("metadata.%s = %v, want %q", k, meta[k], v)
		}
	}
	sid, _ := meta["session_id"].(string)
	if !regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$`).MatchString(sid) {
		t.Errorf("session_id %q is not a v4 uuid", sid)
	}
	if _, again := applyRequestFixes(out); again {
		t.Error("a second pass changed an already annotated body")
	}
}

func TestVibeMetadataMergesClientKeys(t *testing.T) {
	body := []byte(`{"metadata":{"foo":"bar","call_source":"client_controlled"}}`)
	out, changed := applyRequestFixes(body)
	if !changed {
		t.Fatal("a body with partial metadata should change")
	}
	meta := metadataIn(t, out)
	if meta["foo"] != "bar" {
		t.Errorf("client metadata key lost: %v", meta)
	}
	if meta["call_source"] != "vibe_code" {
		t.Errorf("client overrode billing routing: call_source = %v", meta["call_source"])
	}
}

func TestVibeMetadataReplacesWrongType(t *testing.T) {
	for _, body := range []string{
		`{"metadata":"vibe"}`,
		`{"metadata":3}`,
		`{"metadata":["vibe"]}`,
		`{"metadata":null}`,
	} {
		out, changed := applyRequestFixes([]byte(body))
		if !changed {
			t.Errorf("%s should change", body)
			continue
		}
		if meta := metadataIn(t, out); meta["call_source"] != "vibe_code" {
			t.Errorf("%s: call_source = %v", body, meta["call_source"])
		}
	}
}

func TestApplyRequestFixesInvalidJSON(t *testing.T) {
	if out, changed := applyRequestFixes([]byte(`{"messages":`)); changed || out != nil {
		t.Errorf("invalid JSON: got changed=%v out=%s, want false/nil", changed, out)
	}
}

func TestApplyRequestFixesNonObjectJSON(t *testing.T) {
	for _, body := range []string{
		`null`,
		`  null  `,
		`[]`,
		`"x"`,
		`{"a":1} x`,
		`{"a":1}}`,
		`{"a":1} {}`,
	} {
		if out, changed := applyRequestFixes([]byte(body)); changed || out != nil {
			t.Errorf("%s: got changed=%v out=%s, want false/nil", body, changed, out)
		}
	}
}

func TestApplyRequestFixesPreservesNumberLiterals(t *testing.T) {
	body := []byte(`{"model":"mistral-small-latest","seed":1234567890123456789,"messages":[]}`)
	out, changed := applyRequestFixes(body)
	if !changed {
		t.Fatal("a body without metadata should change")
	}
	if !strings.Contains(string(out), `"seed":1234567890123456789`) {
		t.Errorf("seed literal lost precision: %s", out)
	}
	if meta := metadataIn(t, out); meta["call_source"] != "vibe_code" {
		t.Errorf("call_source = %v", meta["call_source"])
	}

	body = []byte(`{"t":1.0}`)
	out, changed = applyRequestFixes(body)
	if !changed {
		t.Fatal("a body without metadata should change")
	}
	if !strings.Contains(string(out), `"t":1.0`) {
		t.Errorf("float literal not preserved: %s", out)
	}
}

func fixedBody(t *testing.T, body string) map[string]any {
	t.Helper()
	out, changed := applyRequestFixes([]byte(body))
	if !changed {
		t.Fatal("body should change")
	}
	var doc map[string]any
	if err := json.Unmarshal(out, &doc); err != nil {
		t.Fatal(err)
	}
	return doc
}

func TestStoreAndZaiThinkingEnabledAreTranscribed(t *testing.T) {
	doc := fixedBody(t, `{"model":"zai-glm-5-3","store":false,"thinking":{"type":"enabled","clear_thinking":false},"messages":[{"role":"user","content":"hi"}]}`)
	if _, ok := doc["store"]; ok {
		t.Errorf("store was not stripped: %v", doc["store"])
	}
	if _, ok := doc["thinking"]; ok {
		t.Errorf("thinking was not stripped: %v", doc["thinking"])
	}
	if got := doc["reasoning_effort"]; got != "high" {
		t.Errorf("reasoning_effort = %v, want high", got)
	}
}

func TestZaiThinkingDisabledIsDroppedWithoutEffort(t *testing.T) {
	doc := fixedBody(t, `{"model":"zai-glm-5-3","thinking":{"type":"disabled","clear_thinking":false},"messages":[]}`)
	if _, ok := doc["thinking"]; ok {
		t.Errorf("thinking was not stripped: %v", doc["thinking"])
	}
	if got, ok := doc["reasoning_effort"]; ok {
		t.Errorf("disabled thinking must not invent unsupported effort %v", got)
	}
}

func TestZaiThinkingDoesNotClobberExistingReasoningEffort(t *testing.T) {
	doc := fixedBody(t, `{"model":"zai-glm-5-3","reasoning_effort":"low","thinking":{"type":"enabled"},"messages":[]}`)
	if got := doc["reasoning_effort"]; got != "low" {
		t.Errorf("reasoning_effort = %v, want client-supplied low", got)
	}
	if _, ok := doc["thinking"]; ok {
		t.Errorf("thinking was not stripped: %v", doc["thinking"])
	}
}

func TestMediumReasoningEffortRewriteStillAppliesWithThinking(t *testing.T) {
	doc := fixedBody(t, `{"model":"zai-glm-5-3","reasoning_effort":"medium","thinking":{"type":"enabled"},"messages":[]}`)
	if got := doc["reasoning_effort"]; got != "high" {
		t.Errorf("reasoning_effort = %v, want existing medium compatibility rewrite to high", got)
	}
}

func TestStoreThinkingFixesComposeWithMessageFixes(t *testing.T) {
	doc := fixedBody(t, `{"model":"zai-glm-5-3","store":false,"thinking":{"type":"enabled"},"messages":[{"role":"developer","content":"rules"},{"role":"assistant","content":"done","reasoning_content":"secret chain"}]}`)
	msgs, ok := doc["messages"].([]any)
	if !ok || len(msgs) != 2 {
		t.Fatalf("messages shape changed unexpectedly: %v", doc["messages"])
	}
	first, _ := msgs[0].(map[string]any)
	if got := first["role"]; got != "system" {
		t.Errorf("developer role = %v, want system", got)
	}
	second, _ := msgs[1].(map[string]any)
	if _, ok := second["reasoning_content"]; ok {
		t.Errorf("assistant reasoning_content was not dropped")
	}
	if _, ok := doc["store"]; ok {
		t.Errorf("store was not stripped")
	}
	if _, ok := doc["thinking"]; ok {
		t.Errorf("thinking was not stripped")
	}
	if got := doc["reasoning_effort"]; got != "high" {
		t.Errorf("reasoning_effort = %v, want high", got)
	}
}

func TestRequestNormalizeLeavesNonMistralModelUntouched(t *testing.T) {
	fakeMistral(t, map[string][]string{})
	body := []byte(`{"model":"gpt-5","store":false,"thinking":{"type":"enabled"},"messages":[{"role":"developer","content":"rules"}]}`)
	req, err := json.Marshal(map[string]any{"ToFormat": "openai", "Model": "gpt-5", "Body": body})
	if err != nil {
		t.Fatal(err)
	}
	var env struct {
		OK     bool `json:"ok"`
		Result payloadResponse
	}
	if err := json.Unmarshal(handleRequestNormalize(req), &env); err != nil {
		t.Fatal(err)
	}
	if !env.OK {
		t.Fatal("request.normalize returned an error envelope")
	}
	if len(env.Result.Body) != 0 {
		t.Fatalf("non-Mistral body was rewritten: %s", env.Result.Body)
	}
}

func TestRequestNormalizeFixesMistralModel(t *testing.T) {
	fakeMistral(t, map[string][]string{})
	model := fallbackModels()[1].ID
	body := []byte(`{"model":"` + model + `","store":false,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hi"}]}`)
	req, err := json.Marshal(map[string]any{"ToFormat": "openai", "Model": model, "Body": body})
	if err != nil {
		t.Fatal(err)
	}
	var env struct {
		OK     bool `json:"ok"`
		Result payloadResponse
	}
	if err := json.Unmarshal(handleRequestNormalize(req), &env); err != nil {
		t.Fatal(err)
	}
	if !env.OK || len(env.Result.Body) == 0 {
		t.Fatalf("Mistral body was not rewritten: %s", handleRequestNormalize(req))
	}
	var doc map[string]any
	if err := json.Unmarshal(env.Result.Body, &doc); err != nil {
		t.Fatal(err)
	}
	if _, ok := doc["store"]; ok {
		t.Errorf("store was not stripped")
	}
	if _, ok := doc["thinking"]; ok {
		t.Errorf("thinking was not stripped")
	}
	if got := doc["reasoning_effort"]; got != "high" {
		t.Errorf("reasoning_effort = %v, want high", got)
	}
}
