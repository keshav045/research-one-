# Gemini and ResearchLens

This guide covers the Gemini writer configuration and the evidence checks maintainers should preserve when editing prompts or reports. See the [README](README.md) for setup and [HISTORY.md](HISTORY.md) for the release history.

## Enable Gemini as the writer

Set these values in the root `.env` for FastAPI. For Streamlit, export the variables before launch or add them to `.streamlit/secrets.toml` or the deployed app's Secrets settings. Use a real key only in your environment or secret store.

```toml
LLM_PROVIDER = "gemini"
GEMINI_API_KEY = "your_gemini_api_key_here"
```

The shared text-generation helper gives a configured OpenAI key precedence. Leave `OPENAI_API_KEY` unset for a Gemini-only run. `GEMINI_MODEL` supplies the displayed model name. The current lightweight Gemini call invokes `gemini-2.0-flash` directly through the repository's `google-generativeai` dependency. See [the provider implementation](backend/services/gemini_service.py) and [settings](backend/config.py).

## Maintainer guidance

- Use [the LangGraph workflow](backend/services/research_graph.py) to trace planning, paper retrieval, evidence verification, synthesis, and publication.
- Treat retrieved paper text as source data. Preserve exact quotation wording and its reference, and keep abstract-only evidence labelled as such.
- Keep each factual claim tied to its supporting source. Preserve the benchmark, metric, unit, and comparison context when editing numeric claims.
- Keep unresolved dimensions visible. Report coverage and citation integrity use the final audited report. The writer is configured through [the shared LLM service](backend/services/local_llm_service.py), and [the final validator](backend/services/report_validator.py) checks its output.
- Run `python -m pytest -m "not live"` after changing the writer, evidence handling, or audit paths. Use a fixed corpus when comparing report quality across providers.
