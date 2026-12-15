# llmrouter

Send OpenAI Chat Completions requests to different model providers from Go.
Check whether a model can handle a request, translate it for the provider,
and meter the answer. Your service controls credentials, HTTP, budgets and retries.

```sh
go get github.com/whilesmartgo/llmrouter
```

## Pick a model

```go
models := llmrouter.Models(func(m llmrouter.ModelInfo) bool {
    return m.Capabilities.ToolCall && m.Limits.Context >= 128000
})
```

`Providers()` and `Models(nil)` list everything in ID order. `Model` takes
the full catalog ID. Use the provider's own model name in the request body.
Some catalog entries are for audio, image or other APIs. Check the model
before each attempt, including fallback candidates.

```go
func prepare(ctx context.Context, body []byte) (*http.Request, error) {
    m, ok := llmrouter.Model("deepseek/deepseek-v4-pro")
    if !ok {
        return nil, errors.New("unknown model")
    }
    if err := m.Check(body); err != nil {
        return nil, err
    }
    p, _ := llmrouter.Provider(m.Provider)
    return p.Adapter().PrepareRequest(ctx, "", os.Getenv(p.APIKeyEnv), body)
}
```

An empty endpoint selects the provider's base URL. To use an operator's
connection, pass its base URL including any version prefix. Pass the key
directly. The library never reads the environment. Google uses the first
key variable listed by models.dev. Avoid logging request URLs because query
authentication includes the key.

## Read an answer

Send the request with your own HTTP client. Disable redirects, set a
timeout, bound the response size and close the body. After a complete read,
pass the bytes to the same provider's adapter.

```go
result, err := p.Adapter().ParseResponse(resp.StatusCode, resp.Header, data)
failure := llmrouter.Classify(resp.StatusCode, err, result.GotOutput)
canRetry := err != nil && failure.CanFallback() && ctx.Err() == nil
```

`result.Body` holds Chat Completions JSON on success. `FinishReason` is
`stop`, `length`, `tool_calls`, `content_filter` or `error`.
`NativeFinishReason` preserves the provider value. HTTP failures return an
error and retain the original body. Handle it as sensitive data.

```go
if result.HasUsage {
    micros, err := llmrouter.Cost(m, result.Usage)
    if err != nil {
        return err
    }
    return record(micros)
}
```

Input includes cache reads and writes. Output includes reasoning. Cost
charges each token once at the catalog's USD per million token rates and
rounds the total up to a whole micro-USD. Missing cache or reasoning rates
use input or output rates respectively. Missing prices return an error.
The estimate uses base token rates only. It excludes tiered pricing and
non-token fees. When usage is absent, keep your own estimate.

## Fallback

For transport failures use `llmrouter.Classify(0, err, false)`. A refused
connection or a complete 429 or 5xx before output gives `NoWork`. A
provider rejection for excessive context gives `ContextExceeded`. Only
these two allow fallback. Use a larger context window for the latter.
Other client errors give `Refused`. Timeouts, interrupted reads and output
already received give `Unknown`. Never retry an uncertain call.

`Order` returns a copy sorted by ascending order then price, preserving ties.
The caller supplies comparable prices for its workload. Share one cooldown
tracker across requests. The third failure in a rolling minute triggers
this example's cooldown.

```go
cooldown := llmrouter.NewCooldown(2, 30*time.Second)
cooldown.Fail("primary")
available := cooldown.Available("primary")
```

## Adapters

OpenAI-compatible providers preserve unknown fields. Provider settings
can drop parameters, clamp temperature with `temperature_min` and
`temperature_max`, and rename parameters. DeepSeek maps
`max_completion_tokens` to `max_tokens`.

Anthropic Messages and Gemini generateContent accept text, system
instructions, function tools with automatic choice, tool results and one
candidate. They reject unsupported top-level parameters. Anthropic defaults
to 1024 output tokens when both limits are absent. For `json_object`, Gemini
requests JSON MIME output and Anthropic receives a system instruction.
Validate the returned object before using it. All adapters reject streaming.

## Catalog and overrides

The first lookup loads both embedded files once. Lookups return independent
copies. `Load(reader)` and `LoadFile(path)` return a separate catalog with
the same lookup methods. Entries in the optional `providers` and `models`
arrays replace or add whole records by ID. For example, save this as
`overrides.json` to add a model to an existing connection.

```json
{"models":[{"id":"openai/local","provider":"openai","model":"local","name":"Local","modalities":{"input":["text"],"output":["text"]},"limits":{"context":8192,"output":1024}}]}
```

See [providers.json](data/providers.json) for provider records. To
refresh the catalog from the repository root, use a file or HTTPS URL.

```sh
go run ./cmd/catalog -in testdata/upstream/models-dev-api-2026-12-16.json -out data/catalog.json
go run ./cmd/catalog -in https://models.dev/api.json -out data/catalog.json
```

Update the pinned fixture and snapshot expectations together when refreshing.
The [fixtures](testdata/README.md) include official documentation examples.
Anthropic and Gemini tests are unverified against live providers.

Go 1.22 or later. MIT license. See [NOTICE](NOTICE) for models.dev credits.
