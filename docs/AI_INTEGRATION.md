# Free, secure AI integration: options investigated (2026-12-21)

**Current state (updated 2026-12-21):** the site's "Source search" is keyword retrieval in the browser. It returns
verbatim passages with citations and never generates text. None of the AI options below has been implemented.

**Search v2 (implemented).** The first version ranked passages by BM25 and showed the best ones whatever their score;
on the 120 hand-written questions it answered 48 of 59 answerable questions but declined none of the 50 it could not
answer. Version 2 is a JavaScript port of the private study's coverage rule: each candidate passage (BM25 top 200) is
scored by the share of the question's words it contains, weighted by their rarity (idf); words found only in a Federal
Register document's title count half. Below 50% coverage, or with fewer than 2 matched words, the search says it has
no supported answer and lists the words it found nowhere. A question that names one of the 15 companies searches only
that company's 10-K. The 50% threshold was chosen on the 24 development questions only (the JS stemmer differs from
the Python one, so the study's threshold could not be copied). Result on all questions (`node web/tests/eval_search.mjs`):

| Search | Answerable questions answered | Unanswerable questions declined |
|---|---|---|
| v1, BM25 | 48 of 59 | 0 of 50 |
| v2, coverage rule | 53 of 59 (dev 14, test 17, holdout 22) | 36 of 50 (dev 6, test 2, holdout 28) |

A unit test keeps both numbers from falling. "Answered" means at least one shown passage comes from the expected
document; it does not check that the passage contains the full answer. Declining is weakest on the test split
(2 of its unanswerable questions), where questions share many words with the corpus.

Constraints: $0 (no paid API), no API key in a public static site, no user data sent to third parties without
consent, and no generated text presented as a source.

| Option | Cost | Key needed | Privacy | Fit for this static site | Verdict |
|---|---|---|---|---|---|
| Hosted LLM free tiers (for example Google Gemini, Groq, Hugging Face Inference) called from the page | $0 within quotas | yes | questions go to the provider; free-tier terms may allow use of inputs | a key in a static page is public; would need a server-side proxy (for example a free serverless worker) with rate limits, plus monitoring so quotas or abuse cannot turn into charges | **rejected for now**: exposes a key or adds a server to secure, and free terms and quotas change |
| In-browser LLM (for example WebLLM or Transformers.js with a small open-weight model) | $0 | no | private: runs on the visitor's device | model download of hundreds of MB or more, needs WebGPU for usable speed, slow or unavailable on many phones; the CSP would need `'wasm-unsafe-eval'` and either a third-party model host or self-hosting large files on Pages | **possible later**, as an opt-in button with a clear download warning |
| Browser built-in AI (Chrome's on-device model APIs) | $0 | no | on-device | availability depends on browser version, hardware and rollout status, which must be checked at build time; other browsers lack it | **possible later**, only as progressive enhancement |
| In-browser semantic search (a small sentence-embedding model, roughly tens of MB, run with Transformers.js; passage embeddings computed at export time) | $0 | no | on-device | improves recall when a question uses different words than the source; still returns only verbatim, cited passages | **recommended next step**: stays non-generative, so nothing can be invented |

## Recommended path

1. Add semantic retrieval next to the keyword search (hybrid ranking), with self-hosted model files, keeping the same refusal rule
   and the "not generative AI" label. Measure it on the existing question sets (`data/assistant_questions.csv`,
   `data/assistant_holdout.csv`) before switching the default.
2. Only after that, consider an opt-in, on-device summariser that may only rephrase the retrieved passages, shows
   them beside its answer, and is labelled as AI-generated. Evaluate it for unsupported statements before release.

Model licences, download sizes and browser support must be re-checked when this is built; they change often, and
the figures above are orders of magnitude, not measurements.
