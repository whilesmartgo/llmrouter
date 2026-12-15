package llmrouter

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
)

type Result struct {
	Body               []byte
	FinishReason       string
	NativeFinishReason string
	Usage              Usage
	HasUsage           bool
	GotOutput          bool
}

type Usage struct {
	Input      int64
	Output     int64
	Reasoning  int64
	CacheRead  int64
	CacheWrite int64
}

type responseError struct {
	status          int
	contextExceeded bool
}

func (e responseError) Error() string { return fmt.Sprintf("provider returned HTTP %d", e.status) }

func (a adapter) ParseResponse(status int, _ http.Header, body []byte) (Result, error) {
	r := Result{Body: body, FinishReason: "error"}
	var text, id, model string
	var calls []toolCall
	var err error
	switch a.API {
	case "openai_chat":
		err = r.openAI(body)
	case "anthropic_messages":
		id, model, text, calls, err = r.anthropic(body)
	case "gemini":
		id, model, text, calls, err = r.gemini(body)
	default:
		return r, errors.New("unknown API")
	}
	r.GotOutput = r.GotOutput || r.Usage.Output > 0
	if status < 200 || status >= 300 {
		r.FinishReason = "error"
		return r, responseError{status, contextMessage(string(body))}
	}
	if err != nil {
		return r, err
	}
	if r.NativeFinishReason == "" {
		return r, errors.New("missing finish reason")
	}
	switch r.NativeFinishReason {
	case "stop", "end_turn", "stop_sequence", "STOP":
		r.FinishReason = "stop"
	case "length", "max_tokens", "MAX_TOKENS", "model_context_window_exceeded":
		r.FinishReason = "length"
	case "tool_calls", "tool_use", "function_call":
		r.FinishReason = "tool_calls"
	case "content_filter", "refusal", "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY":
		r.FinishReason = "content_filter"
	}
	if len(calls) > 0 && r.FinishReason == "stop" {
		r.FinishReason = "tool_calls"
	}
	if a.API != "openai_chat" {
		msg := object{"role": "assistant", "content": text}
		if len(calls) > 0 {
			msg["tool_calls"] = calls
			if text == "" {
				msg["content"] = nil
			}
		}
		out := object{"object": "chat.completion", "choices": []object{{"index": 0, "message": msg, "finish_reason": r.FinishReason}}}
		if id != "" {
			out["id"] = id
		}
		if model != "" {
			out["model"] = model
		}
		if r.HasUsage {
			u := r.Usage
			out["usage"] = object{"prompt_tokens": u.Input, "completion_tokens": u.Output, "total_tokens": u.Input + u.Output,
				"prompt_tokens_details": object{"cached_tokens": u.CacheRead}, "completion_tokens_details": object{"reasoning_tokens": u.Reasoning}}
		}
		r.Body, err = json.Marshal(out)
	}
	return r, err
}

func (r *Result) openAI(body []byte) error {
	var v struct {
		Choices []struct {
			Reason string `json:"finish_reason"`
		}
		Usage struct {
			Input  *int64 `json:"prompt_tokens"`
			Output *int64 `json:"completion_tokens"`
			Prompt struct {
				Cached int64 `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
			Completion struct {
				Reasoning int64 `json:"reasoning_tokens"`
			} `json:"completion_tokens_details"`
		}
	}
	err := json.Unmarshal(body, &v)
	r.GotOutput = len(v.Choices) > 0
	if r.GotOutput {
		r.NativeFinishReason = v.Choices[0].Reason
	}
	u := v.Usage
	if u.Input != nil && u.Output != nil {
		r.HasUsage = true
		r.Usage = Usage{Input: *u.Input, Output: *u.Output, CacheRead: u.Prompt.Cached, Reasoning: u.Completion.Reasoning}
	}
	return err
}

func (r *Result) anthropic(body []byte) (string, string, string, []toolCall, error) {
	var v struct {
		ID, Model string
		Stop      string `json:"stop_reason"`
		Content   []struct {
			Type, Text, ID, Name string
			Input                json.RawMessage
		}
		Usage struct {
			Input   *int64 `json:"input_tokens"`
			Output  *int64 `json:"output_tokens"`
			Read    int64  `json:"cache_read_input_tokens"`
			Write   int64  `json:"cache_creation_input_tokens"`
			Details struct {
				Thinking int64 `json:"thinking_tokens"`
			} `json:"output_tokens_details"`
		}
	}
	err := json.Unmarshal(body, &v)
	r.NativeFinishReason = v.Stop
	r.GotOutput = len(v.Content) > 0
	u := v.Usage
	if u.Input != nil && u.Output != nil {
		r.HasUsage = true
		r.Usage = Usage{Input: *u.Input + u.Read + u.Write, Output: *u.Output, CacheRead: u.Read, CacheWrite: u.Write, Reasoning: u.Details.Thinking}
	}
	var text strings.Builder
	var calls []toolCall
	for _, part := range v.Content {
		switch part.Type {
		case "text":
			text.WriteString(part.Text)
		case "tool_use":
			calls = append(calls, toolCall{part.ID, "function", function{part.Name, string(part.Input)}})
		}
	}
	return v.ID, v.Model, text.String(), calls, err
}

func (r *Result) gemini(body []byte) (string, string, string, []toolCall, error) {
	var v struct {
		ResponseID, ModelVersion string
		PromptFeedback           struct{ BlockReason string }
		Candidates               []struct {
			FinishReason string
			Content      struct {
				Parts []struct {
					Text             string
					Thought          bool
					ThoughtSignature string
					FunctionCall     *struct {
						ID, Name string
						Args     json.RawMessage
					}
				}
			}
		}
		UsageMetadata struct {
			PromptTokenCount                                                     *int64
			CandidatesTokenCount                                                 *int64
			ThoughtsTokenCount, CachedContentTokenCount, ToolUsePromptTokenCount int64
		}
	}
	err := json.Unmarshal(body, &v)
	u := v.UsageMetadata
	if u.PromptTokenCount != nil && u.CandidatesTokenCount != nil {
		r.HasUsage = true
		r.Usage = Usage{Input: *u.PromptTokenCount + u.ToolUsePromptTokenCount, Output: *u.CandidatesTokenCount + u.ThoughtsTokenCount, Reasoning: u.ThoughtsTokenCount, CacheRead: u.CachedContentTokenCount}
	}
	var text strings.Builder
	var calls []toolCall
	r.NativeFinishReason = v.PromptFeedback.BlockReason
	if len(v.Candidates) > 0 {
		r.GotOutput = true
		c := v.Candidates[0]
		r.NativeFinishReason = c.FinishReason
		for i, p := range c.Content.Parts {
			if p.Thought {
				continue
			}
			text.WriteString(p.Text)
			if f := p.FunctionCall; f != nil {
				id := f.ID
				if id == "" {
					id = fmt.Sprintf("call_%s_%d", v.ResponseID, i)
				}
				if p.ThoughtSignature != "" {
					data, _ := json.Marshal([2]string{id, p.ThoughtSignature})
					id = "gemini." + base64.RawURLEncoding.EncodeToString(data)
				}
				args := string(f.Args)
				if args == "" {
					args = "{}"
				}
				calls = append(calls, toolCall{id, "function", function{f.Name, args}})
			}
		}
	}
	return v.ResponseID, v.ModelVersion, text.String(), calls, err
}
