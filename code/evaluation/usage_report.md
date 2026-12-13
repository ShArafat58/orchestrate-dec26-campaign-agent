# Token usage and cost report

Run finished 2026-12-13T07:23:12 over `marketing_requests.csv` (500 requests, 1 s wall time).

| Item | Value |
| --- | --- |
| Endpoint chain | cache replay (see below) |
| Model calls (live) | 0 |
| Calls served from disk cache | 1281 |
| Calls no endpoint could answer (deterministic fallback) | 335 |
| Input tokens | 0 |
| Output tokens | 0 |
| Total tokens | 0 |
| Average tokens per request | 0 |
| Estimated cost at list price (USD) | 0.0000 |
| Estimated cost per request (USD) | 0.00000 |

## By model endpoint

| Endpoint | Live calls | Input tokens | Output tokens | Rate-limit hits | Errors | Price in / out (USD per 1M) | Est. cost (USD) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Tokens behind answers replayed from the cache

Answers produced by earlier live calls of the same run (resumed across free-tier quota windows) are replayed from `code/.cache`. The provider's own token counts were stored with each answer, so the real cost of every answer in this CSV is shown here.

| Endpoint that produced the answer | Answers | Input tokens | Output tokens | Est. cost at list price (USD) |
| --- | --- | --- | --- | --- |
| gemini/gemini-2.5-flash | 201 | 604,524 | 32,702 | 0.2631 |
| gemini/gemini-3.1-flash-lite | 326 | 997,733 | 90,609 | 0.5258 |
| gemini/gemini-3.5-flash-lite | 52 | 165,434 | 10,059 | 0.0748 |
| gemini/gemini-3.8-flash | 1 | 3,179 | 5,506 | 0.0147 |
| gemini/gemma-4-26b-a4b-it | 229 | 693,277 | 487,746 | 1.4273 |
| gemini/gemma-4-31b-it | 436 | 1,332,939 | 728,464 | 2.2210 |
| groq/openai/gpt-oss-120b | 6 | 17,713 | 2,312 | 0.0027 |
| groq/openai/gpt-oss-20b | 3 | 9,663 | 687 | 0.0013 |
| groq/qwen/qwen3.8-27b | 27 | 72,391 | 4,148 | 0.0094 |
| **All replayed answers** | 1281 | 3,896,853 | 1,362,233 | 4.5402 |
| **Per request** | 2.6 | 7,794 | 2,724 | 0.00908 |

## By purpose

| Purpose | Live calls | Cache hits | Input tokens | Output tokens | Failures |
| --- | --- | --- | --- | --- | --- |
| agent_finish | 0 | 5 | 0 | 0 | 0 |
| agent_step | 0 | 847 | 0 | 0 | 158 |
| writer | 0 | 334 | 0 | 0 | 166 |
| writer_retry | 0 | 95 | 0 | 0 | 11 |

Notes

- Token counts are the provider's own usage fields. Cache hits cost nothing and add no tokens; a fresh run with an empty `code/.cache/` reproduces the live numbers.
- Calls go to the first ready endpoint in the chain; a rate-limited endpoint cools down and the call moves on, so one run can mix models. The cache records which endpoint produced each answer.
- Free-tier calls cost nothing in practice; the cost column is what the same tokens would cost at list price (`<PROVIDER>_PRICE_IN` / `_OUT` override).
