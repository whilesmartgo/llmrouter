package llmrouter

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
)

type Adapter interface {
	PrepareRequest(ctx context.Context, endpoint, apiKey string, openAIBody []byte) (*http.Request, error)
	ParseResponse(status int, header http.Header, body []byte) (Result, error)
}

type adapter struct{ ProviderInfo }

func (p ProviderInfo) Adapter() Adapter { return adapter{p} }

type object = map[string]any
type parameters = map[string]json.RawMessage

func parse(body []byte) (parameters, error) {
	var fields parameters
	if err := json.Unmarshal(body, &fields); err != nil {
		return nil, err
	}
	if fields == nil {
		return nil, errors.New("expected a JSON object")
	}
	if raw, ok := fields["stream"]; ok && string(raw) != "false" {
		return nil, errors.New("streaming is unsupported")
	}
	if fields["max_tokens"] != nil && fields["max_completion_tokens"] != nil {
		return nil, errors.New("use only one output limit")
	}
	return fields, nil
}

func (m ModelInfo) Check(body []byte) error {
	f, err := parse(body)
	if err != nil {
		return err
	}
	c := m.Capabilities
	for key, ok := range map[string]bool{
		"tools": c.ToolCall, "tool_choice": c.ToolCall, "parallel_tool_calls": c.ToolCall,
		"reasoning_effort": c.Reasoning, "temperature": c.Temperature,
	} {
		if !ok && f[key] != nil && string(f[key]) != "null" && string(f[key]) != "[]" {
			return fmt.Errorf("%s does not support %s", m.ID, key)
		}
	}
	var in chat
	if err = json.Unmarshal(body, &in); err != nil {
		return err
	}
	if t := in.Format.Type; t != "" && t != "text" && !c.StructuredOutput {
		return fmt.Errorf("%s does not support structured output", m.ID)
	}
	if !slices.Contains(m.Modalities.Output, "text") {
		return fmt.Errorf("%s cannot generate text", m.ID)
	}
	for _, msg := range in.Messages {
		if !c.ToolCall && (msg.Role == "tool" || len(msg.Calls) > 0) {
			return fmt.Errorf("%s does not support tools", m.ID)
		}
		if len(msg.Content) == 0 || msg.Content[0] != '[' {
			continue
		}
		var parts []struct{ Type string }
		if err := json.Unmarshal(msg.Content, &parts); err != nil {
			return err
		}
		for _, part := range parts {
			if part.Type == "text" {
				continue
			}
			modality := map[string]string{"image_url": "image", "input_audio": "audio", "file": "pdf"}[part.Type]
			if !c.Attachment || !slices.Contains(m.Modalities.Input, modality) {
				return fmt.Errorf("%s does not support %s", m.ID, part.Type)
			}
		}
	}
	return nil
}

func (a adapter) PrepareRequest(ctx context.Context, endpoint, key string, body []byte) (*http.Request, error) {
	f, err := parse(body)
	if err != nil {
		return nil, err
	}
	if endpoint == "" {
		endpoint = a.BaseURL
	}
	if !validURL(endpoint) || strings.Contains(endpoint, "?") {
		return nil, errors.New("invalid endpoint")
	}
	endpoint = strings.TrimRight(endpoint, "/")
	if a.API == "openai_chat" {
		endpoint += "/chat/completions"
		if len(a.ParamMappings)+len(a.Constraints)+len(a.DroppedParams) > 0 {
			body, err = a.transform(f)
		}
	} else {
		for k := range f {
			switch k {
			case "model", "messages", "stream", "n", "max_tokens", "max_completion_tokens", "temperature", "top_p", "tools", "tool_choice", "response_format":
			default:
				return nil, fmt.Errorf("%s: unsupported parameter %q", a.API, k)
			}
		}
		var in chat
		if err = json.Unmarshal(body, &in); err != nil {
			return nil, err
		}
		var path string
		path, body, err = in.translate(a.API)
		endpoint += path
	}
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if a.API == "anthropic_messages" {
		req.Header.Set("anthropic-version", "2023-06-01")
	}
	switch a.Auth {
	case "bearer":
		req.Header.Set("Authorization", "Bearer "+key)
	case "x-api-key":
		req.Header.Set("x-api-key", key)
	case "query":
		q := req.URL.Query()
		q.Set("key", key)
		req.URL.RawQuery = q.Encode()
	default:
		return nil, errors.New("unknown authentication method")
	}
	return req, nil
}

func (a adapter) transform(f parameters) ([]byte, error) {
	for _, k := range a.DroppedParams {
		delete(f, k)
	}
	if raw, ok := f["temperature"]; ok && len(a.Constraints) > 0 {
		var t float64
		if err := json.Unmarshal(raw, &t); err != nil {
			return nil, err
		}
		if v, ok := a.Constraints["temperature_max"]; ok {
			t = min(t, v)
		}
		if v, ok := a.Constraints["temperature_min"]; ok {
			t = max(t, v)
		}
		f["temperature"], _ = json.Marshal(t)
	}
	for from, to := range a.ParamMappings {
		if raw, ok := f[from]; ok {
			if _, conflict := f[to]; conflict {
				return nil, fmt.Errorf("conflicting parameter %s", to)
			}
			f[to] = raw
			delete(f, from)
		}
	}
	return json.Marshal(f)
}
