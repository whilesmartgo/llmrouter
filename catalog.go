package llmrouter

import (
	"bytes"
	"embed"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/url"
	"os"
	"slices"
	"strings"
	"sync"
)

//go:embed data/*.json
var files embed.FS

type ProviderInfo struct {
	ID            string             `json:"id"`
	Name          string             `json:"name"`
	API           string             `json:"api"`
	BaseURL       string             `json:"base_url"`
	APIKeyEnv     string             `json:"api_key_env"`
	APIBaseEnv    string             `json:"api_base_env,omitempty"`
	Auth          string             `json:"auth"`
	ParamMappings map[string]string  `json:"param_mappings,omitempty"`
	Constraints   map[string]float64 `json:"constraints,omitempty"`
	DroppedParams []string           `json:"dropped_params,omitempty"`
	Doc           string             `json:"doc"`
	Source        string             `json:"source,omitempty"`
	Region        string             `json:"region"`
}

type ModelInfo struct {
	ID               string       `json:"id"`
	Provider         string       `json:"provider"`
	Model            string       `json:"model"`
	Name             string       `json:"name"`
	Family           string       `json:"family"`
	CanonicalModelID string       `json:"canonical_model_id"`
	Status           string       `json:"status"`
	ReleaseDate      string       `json:"release_date"`
	Knowledge        string       `json:"knowledge"`
	Limits           Limits       `json:"limits"`
	Modalities       Modalities   `json:"modalities"`
	Capabilities     Capabilities `json:"capabilities"`
	Cost             *Prices      `json:"cost"`
}

type Limits struct {
	Context int `json:"context"`
	Output  int `json:"output"`
}

type Modalities struct {
	Input  []string `json:"input"`
	Output []string `json:"output"`
}

type Capabilities struct {
	ToolCall         bool            `json:"tool_call"`
	Reasoning        bool            `json:"reasoning"`
	ReasoningOptions json.RawMessage `json:"reasoning_options,omitempty"`
	StructuredOutput bool            `json:"structured_output"`
	Attachment       bool            `json:"attachment"`
	Temperature      bool            `json:"temperature"`
}

type Prices struct {
	Input      float64  `json:"input"`
	Output     float64  `json:"output"`
	Reasoning  *float64 `json:"reasoning,omitempty"`
	CacheRead  *float64 `json:"cache_read,omitempty"`
	CacheWrite *float64 `json:"cache_write,omitempty"`
}

type Catalog struct {
	providers map[string]ProviderInfo
	models    map[string]ModelInfo
}

var defaults = sync.OnceValue(func() *Catalog {
	c, err := NewCatalog()
	if err != nil {
		panic(err)
	}
	return c
})

func NewCatalog() (*Catalog, error) {
	c := &Catalog{make(map[string]ProviderInfo), make(map[string]ModelInfo)}
	for _, file := range []string{"providers", "catalog"} {
		b, err := files.ReadFile("data/" + file + ".json")
		if err != nil {
			return nil, err
		}
		if err = c.add(file, b); err != nil {
			return nil, err
		}
	}
	return c, nil
}

func Providers() []ProviderInfo                      { return defaults().Providers() }
func Provider(id string) (ProviderInfo, bool)        { return defaults().Provider(id) }
func Model(id string) (ModelInfo, bool)              { return defaults().Model(id) }
func Models(filter func(ModelInfo) bool) []ModelInfo { return defaults().Models(filter) }

func (c *Catalog) Provider(id string) (ProviderInfo, bool) {
	p, ok := c.providers[id]
	p.ParamMappings = maps.Clone(p.ParamMappings)
	p.Constraints = maps.Clone(p.Constraints)
	p.DroppedParams = slices.Clone(p.DroppedParams)
	return p, ok
}

func clone[T any](p *T) *T {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func (c *Catalog) Model(id string) (ModelInfo, bool) {
	m, ok := c.models[id]
	m.Modalities.Input = slices.Clone(m.Modalities.Input)
	m.Modalities.Output = slices.Clone(m.Modalities.Output)
	m.Capabilities.ReasoningOptions = slices.Clone(m.Capabilities.ReasoningOptions)
	if p := clone(m.Cost); p != nil {
		p.CacheRead = clone(p.CacheRead)
		p.CacheWrite = clone(p.CacheWrite)
		p.Reasoning = clone(p.Reasoning)
		m.Cost = p
	}
	return m, ok
}

func (c *Catalog) Providers() []ProviderInfo {
	out := make([]ProviderInfo, 0, len(c.providers))
	for id := range c.providers {
		p, _ := c.Provider(id)
		out = append(out, p)
	}
	slices.SortFunc(out, func(a, b ProviderInfo) int { return strings.Compare(a.ID, b.ID) })
	return out
}

func (c *Catalog) Models(filter func(ModelInfo) bool) []ModelInfo {
	var out []ModelInfo
	for id := range c.models {
		m, _ := c.Model(id)
		if filter == nil || filter(m) {
			out = append(out, m)
		}
	}
	slices.SortFunc(out, func(a, b ModelInfo) int { return strings.Compare(a.ID, b.ID) })
	return out
}

func LoadFile(path string) (*Catalog, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return Load(f)
}

func Load(r io.Reader) (*Catalog, error) {
	var data struct {
		Providers json.RawMessage `json:"providers"`
		Models    json.RawMessage `json:"models"`
	}
	d := json.NewDecoder(r)
	d.DisallowUnknownFields()
	if err := d.Decode(&data); err != nil {
		return nil, err
	}
	if d.Decode(new(any)) != io.EOF {
		return nil, fmt.Errorf("trailing override data")
	}
	if data.Providers == nil && data.Models == nil {
		return nil, fmt.Errorf("expected providers or models")
	}
	base := defaults()
	c := &Catalog{maps.Clone(base.providers), maps.Clone(base.models)}
	if err := c.add("providers", data.Providers); err != nil {
		return nil, err
	}
	if err := c.add("models", data.Models); err != nil {
		return nil, err
	}
	return c, nil
}

func (c *Catalog) add(kind string, b []byte) error {
	if b == nil {
		return nil
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if t, err := dec.Token(); err != nil || t != json.Delim('[') {
		return fmt.Errorf("%s must be an array", kind)
	}
	seen := map[string]bool{}
	for i := 0; dec.More(); i++ {
		var id string
		var err error
		if kind == "providers" {
			var p ProviderInfo
			if err = dec.Decode(&p); err == nil {
				err = p.validate()
			}
			id = p.ID
			c.providers[id] = p
		} else {
			var row struct {
				ModelInfo
				Rates *struct {
					Input      *float64 `json:"input"`
					Output     *float64 `json:"output"`
					Reasoning  *float64 `json:"reasoning"`
					CacheRead  *float64 `json:"cache_read"`
					CacheWrite *float64 `json:"cache_write"`
				} `json:"cost"`
			}
			err = dec.Decode(&row)
			id = row.ID
			if rates := row.Rates; err == nil && rates != nil {
				if rates.Input == nil || rates.Output == nil {
					return fmt.Errorf("%s %q: cost requires input and output", kind, id)
				}
				row.Cost = &Prices{Input: *rates.Input, Output: *rates.Output, Reasoning: rates.Reasoning, CacheRead: rates.CacheRead, CacheWrite: rates.CacheWrite}
			}
			if err == nil {
				err = c.validate(row.ModelInfo)
			}
			c.models[id] = row.ModelInfo
		}
		if strings.TrimSpace(id) == "" {
			return fmt.Errorf("%s[%d]: invalid id", kind, i)
		}
		if err != nil {
			return fmt.Errorf("%s %q: %w", kind, id, err)
		}
		if seen[id] {
			return fmt.Errorf("%s: duplicate %q", kind, id)
		}
		seen[id] = true
	}
	if _, err := dec.Token(); err != nil {
		return err
	}
	if dec.Decode(new(any)) != io.EOF {
		return fmt.Errorf("%s: trailing data", kind)
	}
	return nil
}

func validURL(s string) bool {
	u, err := url.Parse(s)
	return err == nil && (u.Scheme == "https" || u.Scheme == "http") && u.Hostname() != "" && u.User == nil && u.Fragment == ""
}

func (p ProviderInfo) validate() error {
	switch {
	case strings.ContainsAny(p.ID, "/ \t\n") || p.Name == "" || p.APIKeyEnv == "":
		return fmt.Errorf("invalid id, name or api_key_env")
	case p.API != "openai_chat" && p.API != "anthropic_messages" && p.API != "gemini":
		return fmt.Errorf("invalid api %q", p.API)
	case p.Auth != "bearer" && p.Auth != "x-api-key" && p.Auth != "query":
		return fmt.Errorf("invalid auth %q", p.Auth)
	case !validURL(p.BaseURL) || strings.Contains(p.BaseURL, "?"):
		return fmt.Errorf("invalid base_url")
	case p.Region != "cn" && p.Region != "global":
		return fmt.Errorf("invalid region")
	case !validURL(p.Doc) || p.Source != "" && !validURL(p.Source):
		return fmt.Errorf("invalid doc or source")
	}
	if p.API != "openai_chat" && len(p.Constraints)+len(p.ParamMappings)+len(p.DroppedParams) > 0 {
		return fmt.Errorf("parameter overrides require openai_chat")
	}
	for k := range p.Constraints {
		if k != "temperature_max" && k != "temperature_min" {
			return fmt.Errorf("unknown constraint %q", k)
		}
	}
	if lo, ok := p.Constraints["temperature_min"]; ok {
		if hi, set := p.Constraints["temperature_max"]; set && hi < lo {
			return fmt.Errorf("invalid temperature range")
		}
	}
	for k, v := range p.ParamMappings {
		if k == "" || v == "" || v == "stream" || p.ParamMappings[v] != "" {
			return fmt.Errorf("invalid mapping %q", k)
		}
	}
	return nil
}

func (c *Catalog) validate(m ModelInfo) error {
	if _, ok := c.providers[m.Provider]; !ok {
		return fmt.Errorf("unknown provider %q", m.Provider)
	}
	if m.Model == "" || m.Name == "" || m.ID != m.Provider+"/"+m.Model {
		return fmt.Errorf("invalid model, name or id")
	}
	if m.Limits.Context < 0 || m.Limits.Output < 0 {
		return fmt.Errorf("negative limit")
	}
	if len(m.Modalities.Input) == 0 || len(m.Modalities.Output) == 0 {
		return fmt.Errorf("missing modalities")
	}
	if len(m.Capabilities.ReasoningOptions) > 0 {
		var options []struct {
			Type     string
			Values   []string
			Min, Max *int
		}
		if json.Unmarshal(m.Capabilities.ReasoningOptions, &options) != nil || options == nil {
			return fmt.Errorf("invalid reasoning_options")
		}
		for _, opt := range options {
			if opt.Type == "" || opt.Min != nil && opt.Max != nil && *opt.Min > *opt.Max {
				return fmt.Errorf("invalid reasoning option")
			}
		}
	}
	if p := m.Cost; p != nil {
		for _, v := range []*float64{&p.Input, &p.Output, p.CacheRead, p.CacheWrite, p.Reasoning} {
			if v != nil && *v < 0 {
				return fmt.Errorf("negative cost")
			}
		}
	}
	return nil
}
