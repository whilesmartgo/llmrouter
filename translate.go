package llmrouter

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

type chat struct {
	Model    string
	Messages []struct {
		Role    string
		Content json.RawMessage
		Calls   []toolCall `json:"tool_calls"`
		CallID  string     `json:"tool_call_id"`
	}
	Tools []struct {
		Type     string
		Function struct {
			Name        string
			Description string
			Parameters  json.RawMessage
			Strict      bool
		}
	}
	ToolChoice  json.RawMessage       `json:"tool_choice"`
	Format      struct{ Type string } `json:"response_format"`
	Max         int                   `json:"max_tokens"`
	Completion  int                   `json:"max_completion_tokens"`
	Temperature *float64
	TopP        *float64 `json:"top_p"`
	N           int
}

type toolCall struct {
	ID       string   `json:"id"`
	Type     string   `json:"type"`
	Function function `json:"function"`
}

type function struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

func textContent(raw json.RawMessage) (string, error) {
	if len(raw) == 0 {
		return "", nil
	}
	if raw[0] != '[' {
		var s string
		err := json.Unmarshal(raw, &s)
		return s, err
	}
	var parts []struct{ Type, Text string }
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", err
	}
	var s strings.Builder
	for _, p := range parts {
		if p.Type != "text" {
			return "", fmt.Errorf("unsupported content %q", p.Type)
		}
		s.WriteString(p.Text)
	}
	return s.String(), nil
}

func (in chat) translate(api string) (string, []byte, error) {
	gem := api == "gemini"
	if !gem && api != "anthropic_messages" {
		return "", nil, errors.New("unknown API")
	}
	if in.Model == "" || strings.ContainsAny(in.Model, "/?#%:") || in.N > 1 || in.N < 0 || in.Max < 0 || in.Completion < 0 {
		return "", nil, errors.New("invalid model, n or token limit")
	}
	if len(in.ToolChoice) > 0 && string(in.ToolChoice) != `"auto"` {
		return "", nil, errors.New("only automatic tool choice is supported")
	}
	var systems []string
	var messages []object
	calls := map[string]string{}
	for _, msg := range in.Messages {
		role := msg.Role
		text, err := textContent(msg.Content)
		if err != nil {
			return "", nil, err
		}
		if role == "system" || role == "developer" {
			systems = append(systems, text)
			continue
		}
		var parts []object
		switch role {
		case "tool":
			name, ok := calls[msg.CallID]
			if !ok {
				return "", nil, errors.New("unknown tool_call_id")
			}
			role = "user"
			part := object{"type": "tool_result", "tool_use_id": msg.CallID, "content": text}
			if gem {
				id, _ := geminiCall(msg.CallID)
				part = object{"functionResponse": object{"id": id, "name": name, "response": object{"output": text}}}
			}
			parts = append(parts, part)
		case "assistant", "user":
			if text != "" {
				part := object{"text": text}
				if !gem {
					part["type"] = "text"
				}
				parts = append(parts, part)
			}
			for _, call := range msg.Calls {
				fn := call.Function
				var args parameters
				if role != "assistant" || call.Type != "function" || call.ID == "" || fn.Name == "" || json.Unmarshal([]byte(fn.Arguments), &args) != nil || args == nil {
					return "", nil, errors.New("invalid tool call")
				}
				calls[call.ID] = fn.Name
				part := object{"type": "tool_use", "id": call.ID, "name": fn.Name, "input": args}
				if gem {
					id, sig := geminiCall(call.ID)
					part = object{"functionCall": object{"id": id, "name": fn.Name, "args": args}}
					if sig != "" {
						part["thoughtSignature"] = sig
					}
				}
				parts = append(parts, part)
			}
			if gem && role == "assistant" {
				role = "model"
			}
		default:
			return "", nil, fmt.Errorf("unsupported role %q", role)
		}
		if len(parts) == 0 {
			return "", nil, errors.New("empty message")
		}
		field := "content"
		if gem {
			field = "parts"
		}
		if n := len(messages); n > 0 && messages[n-1]["role"] == role {
			prev := messages[n-1]
			prev[field] = append(prev[field].([]object), parts...)
		} else {
			messages = append(messages, object{"role": role, field: parts})
		}
	}
	if len(messages) == 0 {
		return "", nil, errors.New("missing messages")
	}
	out := object{}
	config := out
	path := "/messages"
	limit := max(in.Max, in.Completion)
	if gem {
		path = "/models/" + in.Model + ":generateContent"
		out["contents"] = messages
		config = object{}
		out["generationConfig"] = config
		if limit > 0 {
			config["maxOutputTokens"] = limit
		}
	} else {
		if limit == 0 {
			limit = 1024
		}
		out["max_tokens"] = limit
		out["model"] = in.Model
		out["messages"] = messages
	}
	if in.Temperature != nil {
		config["temperature"] = in.Temperature
	}
	if in.TopP != nil {
		if gem {
			config["topP"] = in.TopP
		} else {
			config["top_p"] = in.TopP
		}
	}
	switch in.Format.Type {
	case "", "text":
	case "json_object":
		if gem {
			config["responseMimeType"] = "application/json"
		} else {
			systems = append(systems, "Return only a valid JSON object. Do not use Markdown or include any other text.")
		}
	default:
		return "", nil, fmt.Errorf("unsupported response format %q", in.Format.Type)
	}
	if len(systems) > 0 {
		system := strings.Join(systems, "\n\n")
		if gem {
			out["systemInstruction"] = object{"parts": []object{{"text": system}}}
		} else {
			out["system"] = system
		}
	}
	var tools []object
	for _, tool := range in.Tools {
		fn := tool.Function
		if tool.Type != "function" || fn.Name == "" || fn.Strict {
			return "", nil, errors.New("expected a non-strict function tool")
		}
		if len(fn.Parameters) == 0 {
			fn.Parameters = json.RawMessage(`{"type":"object","properties":{}}`)
		}
		value := object{"name": fn.Name}
		if fn.Description != "" {
			value["description"] = fn.Description
		}
		if gem {
			value["parametersJsonSchema"] = fn.Parameters
		} else {
			value["input_schema"] = fn.Parameters
		}
		tools = append(tools, value)
	}
	if len(tools) > 0 {
		if gem {
			out["tools"] = []object{{"functionDeclarations": tools}}
		} else {
			out["tools"] = tools
		}
	}
	b, err := json.Marshal(out)
	return path, b, err
}

// The call ID carries the signature through clients that discard nonstandard fields.
func geminiCall(callID string) (string, string) {
	if encoded, ok := strings.CutPrefix(callID, "gemini."); ok {
		var pair [2]string
		b, err := base64.RawURLEncoding.DecodeString(encoded)
		if err == nil && json.Unmarshal(b, &pair) == nil && pair[0] != "" {
			return pair[0], pair[1]
		}
	}
	return callID, ""
}
