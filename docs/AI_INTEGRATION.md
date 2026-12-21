# Free, secure AI integration: options investigated (2026-12-21)

**Current state:** the site's "Source search" is keyword retrieval (BM25 ranking in the browser). It returns
verbatim passages with citations and never generates text. Nothing below has been implemented.

Constraints: $0 (no paid API), no API key in a public static site, no user data sent to third parties without
consent, and no generated text presented as a source.

| Option | Cost | Key needed | Privacy | Fit for this static site | Verdict |
|---|---|---|---|---|---|
| Hosted LLM free tiers (for example Google Gemini, Groq, Hugging Face Inference) called from the page | $0 within quotas | yes | questions go to the provider; free-tier terms may allow use of inputs | a key in a static page is public; would need a server-side proxy (for example a free serverless worker) with rate limits, plus monitoring so quotas or abuse cannot turn into charges | **rejected for now**: exposes a key or adds a server to secure, and free terms and quotas change |
| In-browser LLM (for example WebLLM or Transformers.js with a small open-weight model) | $0 | no | private: runs on the visitor's device | model download of hundreds of MB or more, needs WebGPU for usable speed, slow or unavailable on many phones; the CSP would need `'wasm-unsafe-eval'` and either a third-party model host or self-hosting large files on Pages | **possible later**, as an opt-in button with a clear download warning |
| Browser built-in AI (Chrome's on-device model APIs) | $0 | no | on-device | availability depends on browser version, hardware and rollout status, which must be checked at build time; other browsers lack it | **possible later**, only as progressive enhancement |
| In-browser semantic search (a small sentence-embedding model, roughly tens of MB, run with Transformers.js; passage embeddings computed at export time) | $0 | no | on-device | improves recall when a question uses different words than the source; still returns only verbatim, cited passages | **recommended next step**: stays non-generative, so nothing can be invented |

## Recommended path

1. Add semantic retrieval next to BM25 (hybrid ranking), with self-hosted model files, keeping the same refusal rule
   and the "not generative AI" label. Measure it on the existing question sets (`data/assistant_questions.csv`,
   `data/assistant_holdout.csv`) before switching the default.
2. Only after that, consider an opt-in, on-device summariser that may only rephrase the retrieved passages, shows
   them beside its answer, and is labelled as AI-generated. Evaluate it for unsupported statements before release.

Model licences, download sizes and browser support must be re-checked when this is built; they change often, and
the figures above are orders of magnitude, not measurements.
