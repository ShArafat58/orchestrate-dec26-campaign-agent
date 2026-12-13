# Campaign budget agent (HackerRank Orchestrate, December 2026)

An agent that answers "where should the client's next dollar go?" for 500 marketing requests. For each request it gathers evidence with tools, reads the request's binding rules, books the budget with a checked planner, and writes the plan in the `output.csv` contract. A separate evaluator re-derives every number from the raw tables and gives one verdict per case.

## Setup

Python 3.10 or newer. Only one optional dependency. A provider check runs first and drops any endpoint whose key or model is refused.

```bash
pip install -r code/requirements.txt        # opencv-python-headless, used to read video frames
cp code/.env.example code/.env              # then put ONE provider key in it
```

`.env` settings (see `code/.env.example`):

| Variable | Meaning |
| --- | --- |
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | one key per provider you have |
| `LLM_CHAIN` | ordered endpoints, e.g. `gemini:gemini-2.5-flash,gemini:gemini-3.5-flash-lite,gemini:gemma-3-27b-it,groq:qwen/qwen3.8-27b` |
| `GROQ_MAX_OUTPUT_TOKENS` | cap per request (free Groq allows about 1,000 output tokens per minute) |
| `LLM_REASONING_EFFORT` | Groq reasoning models: `none` (default), `low`, `medium` |
| `LLM_MAX_WAIT_S` | how long one call may wait for a cooling endpoint |
| `<PROVIDER>_PRICE_IN`, `<PROVIDER>_PRICE_OUT` | list prices for the usage report |

Endpoint chain: every call goes to the first ready endpoint. A rate-limited endpoint cools down for the time the provider asks and the call moves on; a refused key, an unknown model or an exhausted daily quota retires the endpoint for the run; a request larger than an account's per-minute ceiling skips that endpoint only for requests that large. Vision calls only go to vision-capable endpoints, and images are subsampled to each endpoint's per-request cap. Without any key the pipeline still runs end to end on deterministic fallbacks (`--offline`).

Long runs on free tiers can be split across days: answered calls are cached, so rerunning the same command replays them at no cost and only sends the calls that are still missing. `main.py` exits with code 3 and says so when some rows used fallbacks.

## Reproduce

From the repository root:

```bash
python code/main.py --limit 5                                   # smoke test
python code/main.py                                             # 500 scored requests -> ./output.csv, code/traces/, code/evaluation/usage_report.md
python code/main.py --input sample_marketing_requests.csv --output code/evaluation/sample_output_generated.csv --traces code/traces_sample --no-usage-report
python code/evaluation/main.py                                  # -> code/evaluation/evaluation.md and sample_accuracy.md
python code/main.py --cache-only                                # rebuild output.csv from cached model answers only, in seconds
python code/package_submission.py                               # check output.csv, build code.zip and chat_transcript.zip
```

`code.zip` holds the contents of this `code/` folder. To rerun from it, unzip it into a folder named `code` inside the challenge checkout (so `dataset/` sits beside it), or pass `--root <checkout>`.

The submitted `output.csv` was produced by `--cache-only` over answers gathered by several resumed free-tier runs; `evaluation/usage_report.md` lists the real provider token counts behind every replayed answer. Requests whose model calls were never answered before the deadline used the deterministic fallbacks; the run prints how many.

Model answers are cached in `code/.cache/llm/` keyed by a hash of the prompt and images, so a rerun reproduces the same CSV at zero cost. Delete the cache to force fresh calls.

## Architecture

```
request ─┬─ constraints.extract_rules  (exact read of caps, block prices, contribution terms, min outcomes)
         ├─ metrics.build_cells        (pooled spend / outcomes / secondary per ad x scope at the cutoff)
         ├─ agent.tool_loop            (model picks tools, max 6 turns, stops on "finish")
         │      tools: get_brief, query_performance, get_limits, get_ab_test, get_video_segments,
         │             get_ad, inspect_creative (vision on the played window), get_reference_delivery,
         │             get_peer_ads, test_timing
         ├─ guardrails                 (inspect any skipped creative under a placement rule; validate and merge the model's rules)
         ├─ planner.plan               (deterministic allocation)
         ├─ agent.write_language       (model writes creative recs, comparisons, rationale)
         └─ output                     (numbers from code, IDs validated, contract checked)
```

| File | Role |
| --- | --- |
| `code/main.py` | entry point, parallel run, CSV writer |
| `code/agent/data.py` | loads the SQLite archive once; every evidence view is filtered by `as_of` |
| `code/agent/metrics.py` | per ad and scope pooling; newest report at the cutoff wins; pending and unavailable states kept |
| `code/agent/constraints.py` | `Constraints` record, exact extraction of contract numbers, validation |
| `code/agent/tools.py` | the agent's tools, A/B arm pooling, test date calculator |
| `code/agent/agent.py` | the bounded tool loop, guardrails, merge, writer, fallbacks |
| `code/agent/planner.py` | eligibility, limits, secondary check, greedy fill or single block |
| `code/agent/media.py` | image loading and video frame sampling inside the played window |
| `code/agent/llm.py` | provider-neutral HTTP client, disk cache, token ledger |
| `code/agent/output.py` | decision metrics, citations, schema validation |
| `code/evaluation/main.py` | evaluator (independent recomputation) |

## Decision policy (planner.py)

A cell is one ad in one scope. It is fundable only if all of these hold at the cutoff:

1. The scope belongs to the case, is `eligible = 1`, and has room (`max_spend_usd` is not 0; `NULL` means no scope cap).
2. The ad is a campaign ad. Peer ads are benchmarks only.
3. The newest visible qualifying-outcome report is settled and above zero. A later signed review replaces an earlier snapshot; a newest report with no count is pending even if an older one had a number.
4. The newest visible secondary report is settled with a non-zero denominator and passes the limit (`<=` or `>=`).
5. Any rule from the request holds: minimum confirmed outcomes, placement or creative requirement, positive net value for `net_value`.

Room for a cell is the minimum of the scope cap and the ad limit in force (`reported_on <= as_of` and `effective_on <= as_of`, newest effective date wins). Limits that are published but not yet effective are shown in the rationale but never used. Shared caps named in the request apply across their ads.

Ranking: lowest cost per outcome, most outcomes per dollar, or highest net value per dollar, by objective. Cells are filled greedily inside scope, ad and shared caps. When the request allows only one indivisible block, each signed block is projected as `floor(price / historical spend x historical outcomes)` and the best projected outcomes (or projected net value after incentives) wins. Anything not supported stays unallocated.

## How comparisons are used

`get_ab_test` pools each arm's deliveries at the cutoff and reports spend, settled outcomes, secondary counts and whether every delivery came from an eligible scope. The writer reports both arms, which met the limit, and what is pending. It credits a single element only when the recorded design isolates it. A comparison never overrides the planner's limit check; a cheaper arm that breaks the secondary limit is reported, not funded. Proposed tests state arms, the one varied element, what stays fixed and a switch rule on both metrics. Test cost and fit (`estimated_cost_usd`, `available_for_test_usd`, `fits_budget`) are computed in code from the stated per-arm media and fees against the balance left after rollout; `fits_deadline` uses the `test_timing` tool (start date is day zero, then full delivery days, then full review days).

## How the evaluator reviews decisions

`code/evaluation/main.py` imports nothing from the agent. For each scored case it checks:

- **Evidence:** the trace shows the brief and performance tools ran; every cited ID exists and was published by the cutoff; a named reference extract was examined.
- **Reasoning:** each decision-metric row is recomputed from raw tables (cost per outcome, secondary rate, `meets_limit`, statuses); analyzed comparisons name completed tests visible for the case; proposed tests have a switch rule; stated test costs are recomputed.
- **Decision:** allocations reconcile to the budget; only eligible scopes and campaign ads; every amount is within its scope cap and in-force ad limit; every funded cell has settled outcomes, a settled secondary rate that passes, and the minimum outcome count; shared caps hold.

It also scores the generated sample plans against the 37 worked plans field by field (`sample_accuracy.md`).

## Nondeterminism and cost

Temperature is 0 and every answer is cached, so a cached rerun is byte-identical. A fresh run can differ where the model's judgement enters: which tools it calls, the creative verdicts, and the wording of the language fields. Budget numbers come from code, so they only change if a creative verdict or a model-read rule changes. Token counts and estimated cost for the submitted run are in `evaluation/usage_report.md`.

## Known limits

- Creative verdicts rely on the vision model seeing up to five frames from the played window (three on Groq qwen); very short on-screen details can be missed.
- Rules that the request states in an unusual phrasing depend on the model reading them; the exact extractor covers the recurring phrasings only, and a model-read number is accepted only if it appears in the request or a visible limit note.
