package llmrouter_test

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/whilesmartgo/llmrouter"
)

func read(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestCatalogCommand(t *testing.T) {
	out := filepath.Join(t.TempDir(), "catalog.json")
	cmd := exec.Command("go", "run", "./cmd/catalog", "-in", "testdata/upstream/models-dev-api-2026-12-16.json", "-out", out)
	if log, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, log)
	}
	if !bytes.Equal(read(t, out), read(t, "data/catalog.json")) {
		t.Fatal("regenerate data/catalog.json")
	}
	all := llmrouter.Models(nil)
	if len(all) != 863 || len(llmrouter.Providers()) != 20 {
		t.Fatal(len(all), len(llmrouter.Providers()))
	}
	for i, m := range all {
		if m.Provider == "inference-coop" || i > 0 && m.ID <= all[i-1].ID {
			t.Fatal(m.ID)
		}
	}
	if len(llmrouter.Models(func(m llmrouter.ModelInfo) bool { return m.Provider == "openrouter" })) != 367 {
		t.Fatal("OpenRouter model count")
	}
}

func TestCatalogIsolation(t *testing.T) {
	m, ok := llmrouter.Model("deepseek/deepseek-v4-pro")
	if !ok || m.Limits.Context != 1048576 || m.Cost.Input != 0.66 || !m.Capabilities.ToolCall || !bytes.Contains(m.Capabilities.ReasoningOptions, []byte("effort")) {
		t.Fatal(m)
	}
	*m.Cost.CacheRead = 42
	m.Modalities.Input[0] = "changed"
	p, _ := llmrouter.Provider("deepseek")
	p.ParamMappings["max_completion_tokens"] = "changed"
	p.BaseURL = "https://example.org"
	other := p
	other.ID = "private"
	m.Provider = other.ID
	m.ID = other.ID + "/" + m.Model
	b, err := json.Marshal(map[string]any{"providers": []llmrouter.ProviderInfo{p, other}, "models": []llmrouter.ModelInfo{m}})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "override.json")
	if err = os.WriteFile(path, b, 0600); err != nil {
		t.Fatal(err)
	}
	c, err := llmrouter.LoadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	got, _ := c.Provider("deepseek")
	if got.BaseURL != p.BaseURL {
		t.Fatal(got)
	}
	if _, ok = c.Model(m.ID); !ok {
		t.Fatal(m.ID)
	}
	if _, ok = llmrouter.Model(m.ID); ok {
		t.Fatal("global override")
	}
	orig, _ := llmrouter.Model("deepseek/deepseek-v4-pro")
	def, _ := llmrouter.Provider("deepseek")
	if *orig.Cost.CacheRead != 0.022 || orig.Modalities.Input[0] != "text" || def.ParamMappings["max_completion_tokens"] != "max_tokens" {
		t.Fatal("mutation escaped")
	}
}

func TestInvalidEntries(t *testing.T) {
	for _, input := range []string{
		`{"providers":[{"id":"bad","api":"missing"}]}`,
		`{"models":[{"id":"openai/bad","provider":"openai","model":"bad","name":"M","modalities":{"input":["text"],"output":["text"]},"cost":{"input":1}}]}`,
		`{"models":[{"id":"bad/m","provider":"bad","model":"m","name":"M"}]}`,
		`{"models":[{"id":"openai/bad","provider":"openai","model":"bad","name":"M","limits":{"output":-1}}]}`,
		`{"models":[{"id":"openai/bad","provider":"openai","model":"bad","name":"M","cost":{"input":"free"}}]}`,
	} {
		if _, err := llmrouter.Load(strings.NewReader(input)); err == nil || !strings.Contains(err.Error(), "bad") {
			t.Fatalf("%s: %v", input, err)
		}
	}
}

func TestCapabilities(t *testing.T) {
	m, _ := llmrouter.Model("openai/gpt-5.4-pro")
	if m.Check([]byte(`{"response_format":{"type":"json_object"}}`)) == nil {
		t.Fatal("accepted structured output")
	}
	m, _ = llmrouter.Model("deepseek/deepseek-v4-pro")
	if err := m.Check([]byte(chatRequest)); err != nil {
		t.Fatal(err)
	}
}

func BenchmarkLookup(b *testing.B) {
	llmrouter.Model("deepseek/deepseek-v4-pro")
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, ok := llmrouter.Model("deepseek/deepseek-v4-pro"); !ok {
			b.Fatal("missing")
		}
	}
}

func BenchmarkFirstLoad(b *testing.B) {
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, err := llmrouter.NewCatalog(); err != nil {
			b.Fatal(err)
		}
	}
}
