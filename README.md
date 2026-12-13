# Campaign Budget Agent

An AI agent that decides where a marketing agency's next dollar should go across 500 client campaign requests. Built for the HackerRank Orchestrate December 2026 challenge, "Are the Campaigns Working?".

## The problem

A marketing agency runs 30 client campaigns. Each campaign has several ads, and an ad can have different versions of its copy, image or video. For every request, the client has:

- a fixed budget,
- one result to improve (lower cost per qualifying outcome, more confirmed outcomes, or more net value),
- a limit on a second metric they want to protect (for example returns at or below 8%, or an approval share at or above 88%),
- an evidence cutoff date (`as_of`). Nothing reported after it may be used.

The agent must decide which ads to fund, in which audience scopes, and how much each gets. It must leave unsupported money unallocated, compare ad versions where a test exists, suggest a creative edit or a new test when useful, cite the exact records behind each claim, and explain what would change the plan.

The data is a set of SQLite tables (scopes, deliveries, outcome reports, secondary reports, ad limits, A/B tests, video segment metrics, ads), 30 campaign briefs, and real image and video creatives. The output is a CSV with eight columns: allocations, unallocated budget, decision metrics, creative recommendations, comparisons, evidence references and a rationale.

## What makes it hard

The requests are full of traps that a naive "pick the cheapest ad" approach falls into:

- **Reports change over time.** A later signed review replaces an earlier snapshot. A newer row can still be pending. Dashboard exports and provisional rows look like results but are not the qualifying count.
- **Limits have dates.** A limit note can be published before the cutoff but only take effect after it, so it must not be used yet.
- **Rules hide in text.** Shared caps across two ads, signed block prices, contribution per unit, and "require at least N confirmed outcomes" appear inside the question or inside limit notes.
- **Not every result is bookable.** Some scopes are ineligible audiences, and peer ads and reference extracts are benchmarks only, often measured on a different definition.
- **Some decisions need the creative itself.** A placement may require a specific caption, a specific framing, or footage from the part of the video that actually played.
- **A/B tests need care.** A test isolates one element only when everything else was held fixed, and a cheaper arm that breaks the secondary limit cannot be funded.

## How I solved it

### 1. Evidence layer
All tables load once into memory. Every evidence view is filtered by the request's cutoff in one place, so no tool or step can see a future report. For each ad in each scope, deliveries are pooled into one evidence cell: spend, qualifying outcomes, secondary numerator and denominator, and the status of each (confirmed, pending or unavailable). The newest visible qualifying report wins. Rows whose own definition says dashboard, operational export or provisional are skipped.

### 2. Agent with tools
A language model runs a bounded tool loop: at most six turns, with an explicit `finish` step. It chooses what to look at next from ten tools:

| Tool | What it does |
| --- | --- |
| `get_brief` | campaign goal, audience and qualifying outcome |
| `query_performance` | pooled results per ad and scope at the cutoff |
| `get_limits` | limits in force, superseded, and not yet effective |
| `get_ab_test` | both arms of a completed test, pooled, with design text |
| `get_video_segments` | playback and CTA clicks by timestamp window |
| `get_ad` | copy, CTA and media of one ad |
| `inspect_creative` | a vision model looks at the real image, or at frames from the played video window, and answers a placement question with visible evidence |
| `get_reference_delivery` | checks whether a named benchmark is comparable |
| `get_peer_ads` | peer creatives and how they were measured |
| `test_timing` | computes when a proposed test would report |

At `finish`, the model states the request's binding rules: minimum outcomes, shared caps, values per outcome, single block, creative requirements, fixed booking options and test terms.

### 3. Guardrails
The model never moves money directly. Its output is checked before use:

- A number the model reads (a cap, a price, a value) is accepted only if it actually appears in the request or a visible limit note.
- A creative requirement is accepted only if the request itself states one. This stops the model from inventing a rule and blocking every ad.
- If a placement requirement exists and the model skipped an ad, the runtime inspects that ad itself before planning.
- If every candidate serves the same asset, the requirement cannot tell them apart. It is treated as an edit to apply, not a reason to drop the ads.
- Exact text patterns for recurring contract terms are cross-checked against the model's reading, and disagreements are logged.

### 4. Deterministic planner
Budget math is rule-shaped and safety-critical, so it lives in code. A cell is fundable only if:

- its scope is eligible and has room,
- the ad is a campaign ad,
- its qualifying outcomes are settled and above zero,
- its secondary rate is settled and passes the limit,
- it meets every rule stated in the request.

Room is the smaller of the scope cap and the ad limit in force. Shared caps apply across their ads. Cells are ranked by the client's objective (lowest cost per outcome, most outcomes per dollar, or highest net value per dollar) and filled greedily. Two special modes cover the rest:

- **Single block:** when only one indivisible booking is allowed, each signed block is projected in whole outcomes, and the best projected outcome or net value wins.
- **Fixed options:** when the request lists fixed booking options, every combination is tested against budget, caps, conflicts and the combined secondary rate.

Anything not supported stays unallocated.

### 5. Writer and output checks
The model writes the creative recommendations, comparison findings, test proposals and rationale from the fixed plan. Every evidence row carries a `planner_status` (funded, or the exact rule or ranking that excluded it) so the writer cannot invent a reason. The rationale must name every funded ad and may not recommend an unfunded one. If it does, it is rewritten once, then replaced by a deterministic version. Test cost and fit are recomputed in code. Every cited ID is checked against real records.

### 6. Model chain and cost control
The client sends plain HTTP to several providers (Gemini, Gemma, Groq and others) in a chain:

- A rate-limited model cools down while calls move to the next one.
- A model with an exhausted quota or a refused key is retired for the run.
- Vision calls go only to vision-capable models.

Every answer is cached on disk, so an interrupted run resumes without paying again. The whole run used free tiers only.

## Evaluation

The evaluator is independent: it imports nothing from the agent and recomputes every number from the raw tables. For each of the 500 scored requests it gives one verdict, checking three things:

- **Evidence:** did the agent read the brief and performance, and cite only real records published before the cutoff?
- **Reasoning:** do the reported metrics match an independent recomputation, and do comparisons cite real completed tests?
- **Decision:** does the plan reconcile to the budget, fund only eligible scopes and campaign ads, stay inside caps and limits, and keep every funded cell within the secondary limit?

It also scores the agent against the 37 worked sample plans, field by field.

| Check | Result |
| --- | --- |
| Sample allocations exactly right | 37 / 37 |
| Sample unallocated budget exactly right | 37 / 37 |
| Sample decision-metric fields | 270 / 270 |
| Sample evidence citation recall | 96.9% |
| Scored verdicts | PASS 411, WARN 89, FAIL 0 |

Most warnings mean a guardrail had to inspect a creative the model skipped, which is the safety layer doing its job.

## Examples of traps it handles

- **case_82:** a $125 limit was published before the cutoff but takes effect after it. The plan ignores it and books $72 + $38 under the $110 shared cap stated in the question.
- **case_164:** a newer dashboard export (27) sits beside the signed reconciliation (23). The signed count is used.
- **case_189:** the request says to use the latest published snapshot while reconciliation is pending. The cheaper ad ($5.18 per verified workflow, 86.7% against an 82% floor) is funded.
- **case_293:** three fixed options are listed. Buying Seattle and Boston separately (20 projected orders at exactly the 10% limit) beats the bundle (17).
- **case_41:** an A/B test isolates one added opening line. The edited ad wins at $3.80 per claim against $8.64, and both arms stay under the limit.

## Tech stack

- Python 3.10+, standard library only for HTTP and data
- SQLite (read-only), CSV
- OpenCV for sampling video frames inside the played window
- Gemini, Gemma 4 and Groq models through one provider-neutral client with a disk cache

## Project structure

```
code/
  main.py                 run the agent over all requests
  agent/
    data.py               archive loader, cutoff filtering
    metrics.py            evidence cells and report selection
    constraints.py        request rules and validation
    tools.py              the agent's tools
    agent.py              tool loop, guardrails, writer
    planner.py            budget allocation
    media.py              image and video frame loading
    llm.py                model chain, cache, token ledger
    output.py             output columns and citation checks
    usage.py              token and cost report
  evaluation/
    main.py               independent evaluator
    evaluation.md         one verdict per scored case
    usage_report.md       tokens and cost behind the submitted run
  README.md               detailed technical notes
```

## Run

```
pip install -r code/requirements.txt
python code/main.py
python code/evaluation/main.py
```

Put one or more provider keys in `code/.env` (see `code/.env.example`). Without a key the pipeline still runs end to end on its deterministic paths.

## Known limitations

- The submitted run used free tiers only. 1,283 model answers were used; 335 calls were never answered before the deadline, so those rows used the deterministic wording. Allocations do not depend on that wording.
- Cache keys still differ between processes in some cases, so a resumed run can repeat calls it already paid for. With more time, this is the first thing I would fix.
- Creative checks see a few sampled frames, so very short on-screen details can be missed.
