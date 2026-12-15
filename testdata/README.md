# Fixtures

* [chat-completion.json](chat-completion.json) is the official [OpenAI Chat Completions documentation example](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), copied from Workspace's Chat service.
* [anthropic.json](anthropic.json) is the [Messages HTTP 200 example](https://platform.claude.com/docs/en/api/messages/create). [anthropic-tool.json](anthropic-tool.json) is the [tool use response example](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls).
* [gemini.json](gemini.json) and [gemini-tool.json](gemini-tool.json) are the generateContent text and function call responses from Google's [Interactions migration guide](https://ai.google.dev/gemini-api/docs/migrate-to-interactions).
* [The December 16, 2026 snapshot](upstream/models-dev-api-2026-12-16.json) contains the original provider entries from [models.dev](https://models.dev/api.json) for the supported providers plus inference-coop to test exclusion. See [NOTICE](../NOTICE).

Anthropic and Gemini tests use published examples and are unverified against live providers.
