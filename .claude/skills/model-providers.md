# Calling model providers

Use the local gateway at `http://localhost:8080` for live integration checks. It accepts
`$ANTHROPIC_AUTH_TOKEN` as a placeholder for all three providers and substitutes the real
credential before forwarding the request. Set provider variables only on the command that
makes the call so they do not leak into tests.

| Provider  | Variables                                                                                     | Example model                     |
| --------- | --------------------------------------------------------------------------------------------- | --------------------------------- |
| OpenAI    | `OPENAI_BASE_URL=http://localhost:8080/openai/v1`, `OPENAI_API_KEY=$ANTHROPIC_AUTH_TOKEN`     | `system.ai.gpt-6-luna`            |
| Gemini    | `GOOGLE_GEMINI_BASE_URL=http://localhost:8080/gemini`, `GOOGLE_API_KEY=$ANTHROPIC_AUTH_TOKEN` | `system.ai.gemini-3-1-flash-lite` |
| Anthropic | `ANTHROPIC_BASE_URL=http://localhost:8080/anthropic` and `ANTHROPIC_AUTH_TOKEN`, already set  | `system.ai.claude-haiku-5-5`      |

Use `system.ai.` model names. The provider's own model names do not resolve. Prioritize models
named in the issue or PR over the examples in the table.

When parameter support varies across model families or generations, send the same request
to a model that accepts the value and one that needs a fallback. For example, when checking
how the AI Gateway translates `reasoning_effort="none"`, try both `system.ai.gemini-3-1-flash-lite`
(accepts `minimal`) and `system.ai.gemini-3-8-flash` (requires at least `low`).

Keep calls to a handful of short requests. If a gateway error is unrelated to the behavior
under test, treat that provider as unavailable and skip retries.

The legacy `google-generativeai` SDK ignores `GOOGLE_GEMINI_BASE_URL`. Configure it in code with
`genai.configure(transport="rest", client_options={"api_endpoint": "http://localhost:8080/gemini"})`.
