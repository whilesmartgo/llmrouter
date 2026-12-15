package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/whilesmartgo/llmrouter"
)

func main() {
	in := flag.String("in", "", "models.dev API file or HTTPS URL")
	out := flag.String("out", "data/catalog.json", "catalog destination")
	flag.Parse()
	if err := generate(*in, *out); err != nil {
		log.Fatal(err)
	}
}

func open(path string) (io.ReadCloser, error) {
	if !strings.HasPrefix(path, "https://") {
		return os.Open(path)
	}
	client := http.Client{Timeout: time.Minute}
	res, err := client.Get(path)
	if err != nil {
		return nil, err
	}
	if res.StatusCode != http.StatusOK {
		res.Body.Close()
		return nil, fmt.Errorf("catalog: %s", res.Status)
	}
	return res.Body, nil
}

type upstream struct {
	ID               string               `json:"id"`
	Name             string               `json:"name"`
	Family           string               `json:"family"`
	CanonicalModelID string               `json:"canonical_model_id"`
	Status           string               `json:"status"`
	ReleaseDate      string               `json:"release_date"`
	Knowledge        string               `json:"knowledge"`
	Limit            llmrouter.Limits     `json:"limit"`
	Modalities       llmrouter.Modalities `json:"modalities"`
	Cost             *llmrouter.Prices    `json:"cost"`
	llmrouter.Capabilities
}

func generate(path, out string) error {
	b, err := os.ReadFile("data/providers.json")
	if err != nil {
		return err
	}
	var providers []llmrouter.ProviderInfo
	if err = json.Unmarshal(b, &providers); err != nil {
		return err
	}
	f, err := open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var source map[string]json.RawMessage
	dec := json.NewDecoder(f)
	if err = dec.Decode(&source); err != nil {
		return err
	}
	if dec.Decode(new(any)) != io.EOF {
		return fmt.Errorf("trailing catalog data")
	}
	var models []llmrouter.ModelInfo
	for _, p := range providers {
		raw, ok := source[p.ID]
		if !ok {
			continue
		}
		var entry struct{ Models map[string]upstream }
		if err = json.Unmarshal(raw, &entry); err != nil {
			return fmt.Errorf("%s: %w", p.ID, err)
		}
		for k, m := range entry.Models {
			if k != m.ID || k == "" || m.Name == "" {
				return fmt.Errorf("%s/%s: invalid model", p.ID, k)
			}
			models = append(models, llmrouter.ModelInfo{
				ID: p.ID + "/" + k, Provider: p.ID, Model: k, Name: m.Name,
				Family: m.Family, CanonicalModelID: m.CanonicalModelID, Status: m.Status,
				ReleaseDate: m.ReleaseDate, Knowledge: m.Knowledge, Limits: m.Limit,
				Modalities: m.Modalities, Capabilities: m.Capabilities, Cost: m.Cost,
			})
		}
	}
	if len(models) == 0 {
		return fmt.Errorf("no matching models")
	}
	slices.SortFunc(models, func(a, b llmrouter.ModelInfo) int { return strings.Compare(a.ID, b.ID) })
	b, err = json.Marshal(models)
	if err != nil {
		return err
	}
	return os.WriteFile(out, append(b, '\n'), 0644)
}
