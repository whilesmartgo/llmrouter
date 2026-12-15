package llmrouter_test

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/whilesmartgo/llmrouter"
)

const chatRequest = `{
 "model":"deepseek-v4-pro",
 "messages":[{"role":"system","content":"Respond briefly."},{"role":"user","content":"Hello"}],
 "response_format":{"type":"json_object"},"max_completion_tokens":128,"stream":false
}`

func exchange(t *testing.T, p llmrouter.ProviderInfo, input, fixture string, check func(*http.Request, []byte)) llmrouter.Result {
	t.Helper()
	data := read(t, "testdata/"+fixture+".json")
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != "POST" || r.Header.Get("Content-Type") != "application/json" {
			t.Error("expected JSON POST")
		}
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
		}
		check(r, b)
		w.Header().Set("Content-Type", "application/json")
		w.Write(data)
	}))
	defer server.Close()
	a := p.Adapter()
	req, err := a.PrepareRequest(context.Background(), server.URL+"/v1/", "test-key", []byte(input))
	if err != nil {
		t.Fatal(err)
	}
	res, err := server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	b, err := io.ReadAll(res.Body)
	if err != nil {
		t.Fatal(err)
	}
	result, err := a.ParseResponse(res.StatusCode, res.Header, b)
	if err != nil {
		t.Fatal(err)
	}
	if result.FinishReason != "stop" || !result.HasUsage || !result.GotOutput {
		t.Fatal(result)
	}
	return result
}

func contains(t *testing.T, b []byte, values ...string) {
	t.Helper()
	var compact bytes.Buffer
	if err := json.Compact(&compact, b); err != nil {
		t.Error(err)
		return
	}
	for _, v := range values {
		if !strings.Contains(compact.String(), v) {
			t.Errorf("missing %s in %s", v, b)
		}
	}
}

func TestOpenAI(t *testing.T) {
	p, _ := llmrouter.Provider("deepseek")
	p.Constraints = map[string]float64{"temperature_max": 1}
	p.DroppedParams = []string{"drop"}
	input := strings.Replace(chatRequest, `"stream":false`, `"stream":false,"temperature":1.5,"drop":1,"extra":{"n":9007199254740993}`, 1)
	got := exchange(t, p, input, "chat-completion", func(r *http.Request, b []byte) {
		if r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer test-key" {
			t.Error("wrong path or auth")
		}
		contains(t, b, `"max_tokens":128`, `"extra":{"n":9007199254740993}`)
		var f map[string]json.RawMessage
		if json.Unmarshal(b, &f) != nil || string(f["temperature"]) != "1" || f["drop"] != nil || f["max_completion_tokens"] != nil {
			t.Error(string(b))
		}
	})
	if got.NativeFinishReason != "stop" || got.Usage != (llmrouter.Usage{Input: 19, Output: 10}) || !bytes.Equal(got.Body, read(t, "testdata/chat-completion.json")) {
		t.Fatal(got)
	}
}

func TestAnthropicDocumentedExample(t *testing.T) {
	p, _ := llmrouter.Provider("anthropic")
	got := exchange(t, p, strings.Replace(chatRequest, "deepseek-v4-pro", "claude-opus-5-5", 1), "anthropic", func(r *http.Request, b []byte) {
		if r.URL.Path != "/v1/messages" || r.Header.Get("x-api-key") != "test-key" || r.Header.Get("anthropic-version") != "2023-06-01" {
			t.Error("wrong path or headers")
		}
		contains(t, b, `"system":"Respond briefly.`, `JSON object`, `"max_tokens":128`, `"role":"user"`, `"text":"Hello"`)
	})
	if got.NativeFinishReason != "end_turn" || got.Usage != (llmrouter.Usage{Input: 6197, Output: 503, CacheRead: 2051, CacheWrite: 2051}) {
		t.Fatal(got)
	}
	contains(t, got.Body, `"content":"Hi! My name is Claude."`, `"prompt_tokens":6197`, `"finish_reason":"stop"`)
}

func TestGeminiDocumentedExample(t *testing.T) {
	p, _ := llmrouter.Provider("google")
	got := exchange(t, p, strings.Replace(chatRequest, "deepseek-v4-pro", "gemini-2.5-flash", 1), "gemini", func(r *http.Request, b []byte) {
		if r.URL.Path != "/v1/models/gemini-2.5-flash:generateContent" || r.URL.Query().Get("key") != "test-key" {
			t.Error("wrong path or key")
		}
		contains(t, b, `"systemInstruction":{"parts":[{"text":"Respond briefly."}]}`, `"maxOutputTokens":128`, `"responseMimeType":"application/json"`, `"text":"Hello"`)
	})
	if got.NativeFinishReason != "STOP" || got.Usage != (llmrouter.Usage{Input: 4, Output: 12}) {
		t.Fatal(got)
	}
	contains(t, got.Body, `"content":"Why did the chicken`, `"total_tokens":16`, `"finish_reason":"stop"`)
}

func TestRefuseStreaming(t *testing.T) {
	for _, p := range llmrouter.Providers() {
		if _, err := p.Adapter().PrepareRequest(context.Background(), "", "", []byte(strings.Replace(chatRequest, "false", "true", 1))); err == nil {
			t.Fatal(p.ID)
		}
	}
}

func TestProviderFailure(t *testing.T) {
	p, _ := llmrouter.Provider("openai")
	for _, tt := range []struct {
		status int
		body   []byte
		want   llmrouter.Failure
	}{
		{503, nil, llmrouter.NoWork}, {429, read(t, "testdata/chat-completion.json"), llmrouter.Unknown},
		{400, []byte("prompt is too long"), llmrouter.ContextExceeded}, {403, nil, llmrouter.Refused},
	} {
		r, err := p.Adapter().ParseResponse(tt.status, nil, tt.body)
		if err == nil || llmrouter.Classify(tt.status, err, r.GotOutput) != tt.want {
			t.Fatal(tt.status, err)
		}
	}
}

func TestToolRoundTripDocumentedExamples(t *testing.T) {
	for _, tc := range []struct {
		provider, model, fixture, native string
		fields                           []string
	}{
		{"google", "gemini-2.5-flash", "gemini", "STOP", []string{`"functionDeclarations"`, `"parametersJsonSchema"`, `"functionCall"`, `"functionResponse"`, `"output":"Sunny"`, `"location":"Boston, MA"`}},
		{"anthropic", "claude-opus-5-5", "anthropic", "tool_use", []string{`"input_schema"`, `"type":"tool_use"`, `"type":"tool_result"`, `"content":"Sunny"`, `"tool_use_id":"toolu_01A09q90qw90lq917835lq9"`}},
	} {
		t.Run(tc.fixture, func(t *testing.T) {
			p, _ := llmrouter.Provider(tc.provider)
			r, err := p.Adapter().ParseResponse(200, nil, read(t, "testdata/"+tc.fixture+"-tool.json"))
			if err != nil || r.FinishReason != "tool_calls" || r.NativeFinishReason != tc.native || r.HasUsage {
				t.Fatal(err, r)
			}
			var answer struct {
				Choices []struct{ Message json.RawMessage }
			}
			if err = json.Unmarshal(r.Body, &answer); err != nil || len(answer.Choices) != 1 {
				t.Fatal(err, string(r.Body))
			}
			msg := answer.Choices[0].Message
			var assistant struct {
				Calls []struct{ ID string } `json:"tool_calls"`
			}
			if json.Unmarshal(msg, &assistant) != nil || len(assistant.Calls) != 1 || assistant.Calls[0].ID == "" {
				t.Fatal(string(msg))
			}
			input := `{"model":"` + tc.model + `","messages":[{"role":"user","content":"Check the weather."},` + string(msg) + `,{"role":"tool","tool_call_id":"` + assistant.Calls[0].ID + `","content":"Sunny"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get the current weather","parameters":{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}}}]}`
			exchange(t, p, input, tc.fixture, func(_ *http.Request, b []byte) { contains(t, b, tc.fields...) })
		})
	}
}
