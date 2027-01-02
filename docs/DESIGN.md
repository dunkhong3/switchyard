# Switchyard: LLM Router Design Doc

Nov 29, 2026 · @Dunk Hong

## 0. Operating instructions for Claude Code

Build Switchyard alone, milestone by milestone (§19), and stop only for the human-action items in §0.5. This section is your contract and overrides anything else in the doc.

### 0.1 Reading this doc

- This doc is the source of truth and lives at `docs/DESIGN.md`. If it was pasted into chat instead of saved there, ask the human to save the file first (the only question you may ever ask); retyping a document this long through a model truncates it silently.
- First session: read the whole doc in chunks. Later sessions: read `CLAUDE.md`, then `PROGRESS.md`, then only the sections the current milestone cites.
- Section numbers (§7, §7.4) are stable names. Milestones are M0–M18, experiments E1–E10, human-action items H1–H8.
- MUST means required for the milestone to pass. SHOULD means do it unless an ADR records why not. MAY means optional.

### 0.2 Autonomy

- Do not ask the human questions. When this doc is silent or ambiguous, pick the simplest option that serves §2, write an ADR (`docs/decisions/NNNN-<slug>.md`, template in §21.3), and continue.
- When this doc disagrees with reality (an API field renamed, a vLLM flag changed, a dataset moved), trust reality. Verify against official docs or the pinned version's `--help`, adapt, write an ADR, and correct this doc with a line in `docs/DESIGN_CHANGELOG.md`.
- Never idle on a blocker. Log it under “What waits on the owner” in `PROGRESS.md`, keep going with fakes, and move to the next unblocked task.
- Finish a milestone before starting the next. Never leave a milestone with failing tests.

### 0.3 Hard rules

These are never broken, even where a later section seems to allow it.

1. **No spending without both flags.** Paid API calls run only when `SWITCHYARD_ALLOW_PAID=1` and `SWITCHYARD_DEV_BUDGET_USD` is above 0. Every paid call during development goes through the spend guard (§14.3), which refuses calls once the dev budget is used up.
2. **No accounts or provisioning.** Never sign up for a service, accept license terms, rent a GPU, or enter payment details.
3. **No secrets in git.** `.env` is gitignored, `.env.example` lists variable names only, and detect-secrets runs in pre-commit and CI. Logs redact keys (§16.2).
4. **No publishing.** Never create a remote repo, open a PR, or publish a package. The human adds the remote (H8), and once they have, every commit is pushed to `main`, as the owner's rules in `CLAUDE.md` ask (ADR 0009).
5. **No untrusted code on the host.** Model-generated code runs only inside the eval sandbox (§16.4).
6. **Safe weights only.** Never set `trust_remote_code=True`. Load safetensors only, prefer ungated Apache-2.0 or MIT models so no license click-through is needed, and pin every model to a commit revision.
7. **Mind the disk.** Check free space before downloading weights and keep at least 20% free. Record every download (model, revision, size) in `docs/history.md`.
8. **No sudo, no global installs.** Python dependencies go through `uv`. Missing system tools (Docker, CUDA driver, llama.cpp) are human-action items. The one exception is uv itself: if it is missing, install it with its official standalone installer into the home directory, without sudo, and let uv provide Python 3.12.
9. **Never invent results.** Numbers in the README and `docs/results/` come only from saved runs (§15.2). Without a GPU, write “not measured yet”, never an estimate dressed up as a result.
10. **No training on API outputs.** Provider terms restrict using their outputs to train models (§16.6). Training data comes from open-weight models and verifiers only.
11. **No scraping.** Network use is limited to package installs, official docs, and public Hugging Face datasets and models.

### 0.4 Session protocol

At the start of every session:

1. Run `git status`. If the tree is dirty, read the diff and finish your own unfinished change; never discard work you did not write.
2. Read `CLAUDE.md` and `PROGRESS.md`, then the sections the current milestone cites.
3. Run `make check` to confirm a green baseline before changing anything.

While working:

- One task per commit, with a Conventional Commits message whose scope is the milestone, such as `feat(m1): add the fake provider` (ADR 0009). Run `make check` before every commit and never commit red.
- Write tests first for money, budget, translation and context-fitting code, because bugs there are silent and expensive.
- Keep files under about 400 lines and split them by responsibility as they grow.

Before the session ends or context runs low:

- Update `PROGRESS.md`, which stays one page: what is done, the exact next step and what waits on a human. What a milestone did and measured goes to `docs/history.md`, with links to its result files.
- Commit.

### 0.5 Human-action items

Only H1 is required. H2–H4 are optional one-time setup, done before kickoff; H5–H8 are optional at any time. None of them is ever waited on: each has a fallback, and the project finishes ready to use without them (§0.8).

| ID | The human does this | It unblocks | Fallback until then |
| --- | --- | --- | --- |
| H1 | Saves this doc as `docs/DESIGN.md` in an empty git repo and starts you there | Everything | None |
| H2 | Adds provider keys to `.env` and sets both spend flags (§0.3 rule 1) | Paid evals, recorded fixtures, the LLM judge | Fakes, local models and public precomputed data; API models keep catalog priors until live traffic teaches the router (§14.11) |
| H3 | Starts you on a machine with an NVIDIA GPU and CUDA driver, or runs vLLM there and puts its URL in config | Real local serving (M10), efficiency benchmarks (M11) | Fake vLLM server (§10.7) and llama.cpp on CPU |
| H4 | Installs Docker and, optionally, llama.cpp | Code-eval sandbox, compose stack, llama.cpp tests | Skip those tests with a recorded reason |
| H5 | Labels 150 items with `switchyard label` | Judge calibration (§14.5) | Automatic calibration against code-scored items (§14.5) |
| H6 | Points the trading-agents and long-horizon-agents projects at Switchyard | Personal workload (§14.1) | Synthetic workload suites (§14.11) |
| H7 | Sets `lifecycle.promotion: manual` and approves each promotion | Human sign-off on each promotion (§11.6) | Promotion is automatic once every gate passes (§11.6) |
| H8 | Creates the GitHub repo and pushes | Publishing | Local only |

Serving benchmarks (M11) MUST run their load generator on the GPU host itself, because network hops add noise to latency numbers.

### 0.6 Definition of done for every milestone

- Every acceptance check listed for the milestone in §19 passes, using the listed command.
- `make check` passes: ruff, pyright, and pytest with the coverage gates in §20.
- New behavior is documented in the README or `docs/`, and new config keys appear in the example config (§18).
- `PROGRESS.md` is updated, the work is committed, and the commit is tagged `m<n>`.

### 0.7 Engineering bar

- Type hints everywhere, with pyright in strict mode for the `core`, `routing`, `cost`, `context` and `governance` packages.
- Nothing blocks the event loop. CPU-heavy work such as embeddings and tokenizing long prompts runs in a worker thread or process pool.
- Every routing decision is reproducible from (request, state snapshot, config hash, router version, seed), except logged exploration.
- Time comes from an injected clock and randomness from an injected seeded RNG. Logic never calls `time.time()` or the global `random` module directly.
- Errors are typed, with no bare `except`. Logs are structured JSON, never contain secrets, and contain prompt text only when content logging is on.

### 0.8 Unattended from kickoff to a system ready to use

The human starts you once and does not check in. Work through every milestone to M18 without stopping to report or to wait for review. If a session ends early, the next one, started with the same prompt by hand or by a scheduler, resumes from `PROGRESS.md` (§0.4).

Nothing after kickoff needs a person:

- **Training data.** The router trains on synthetic workload suites that you generate, labeled by real model runs (§14.11).
- **Judge calibration.** The judge calibrates itself against items that code can score (§14.5).
- **Promotion.** A new router goes live as soon as it passes every gate (§11.6).
- **Spending.** The human's one-time consent in `.env` covers it: provider keys, `SWITCHYARD_ALLOW_PAID=1` and a dev budget (§0.3 rule 1). Without them, everything runs on fakes and local models.

Done means ready to use, on whatever this machine has:

1. `switchyard config init` writes `config/switchyard.yaml` for this machine: providers whose keys are in `.env`, without the models that the catalog marks as `unmeasured`, local models that were served (H3), the §18.3 budgets, and no approval rules, so no request waits for a person until the human adds rules.
2. The router trained by the bootstrap (§14.11) is live, or the bootstrap report says why the `prior` policy is.
3. `make serve` starts the gateway, and `docs/HANDOFF.md` gives the base URL, how to create a client key (`switchyard keys create`), how to point the trading-agents and long-horizon-agents projects at it (§5.9), the measured results with links, and what still runs on priors.

## 1. Summary

Switchyard is a self-hosted LLM gateway that sends each request to the cheapest model likely to answer it well, either an open-weight model on local vLLM or a frontier API, and proves the savings with measured cost, latency and quality.

Apps switch to it by changing a base URL. For every request it predicts each candidate model's chance of an acceptable answer, its cost (including prompt-cache discounts and GPU economics) and its latency (including the local GPU queue). It then picks a model under the app's budget, latency target and privacy rules, and logs the decision with every reason. An offline loop of evals, benchmarks and replay checks that routing kept quality, and promotes a new router only after it passes every gate.

### 1.1 Is this an agent harness?

No. It is the layer under an agent harness: the inference control plane every model call passes through. It is agent-aware where agents differ from chat:

- multi-turn sessions, where switching models throws away a warm prompt cache;
- context windows that a small local model cannot hold;
- tool calls that must parse and match their schema;
- long runs that need a spending cap and human approval.

It ships one small reference agent loop (§14.1, the AgentLoop suite) only to benchmark routing on multi-step tool tasks. Planning and tool execution stay in the agents themselves.

### 1.2 What it demonstrates

| Area | Shown by |
| --- | --- |
| Inference efficiency | vLLM tuning, quantization, speculative decoding, KV-cache and VRAM planning, measured $/M tokens and joules per token (§10, §15) |
| ML for routing | Learned quality predictors, calibration, cascades with verifiers, contextual bandits, off-policy evaluation (§7, §14) |
| Agent infrastructure | Session-aware routing, context fitting, tool-call validation, budget leases, approvals, runaway-loop protection (§9, §11) |
| Evaluation rigor | Judges calibrated against human labels, paired statistics with confidence intervals, counterfactual replay (§14) |
| Production engineering | Retries, circuit breakers, admission control, tracing, an audit log, budgets that cannot overspend (§11–§13) |

### 1.3 Numbers it will publish

Each number is measured by a named experiment (§15) and published with its method, hardware and confidence interval, including misses.

1. Cost saved versus always using the frontier model, at no more than a 2-point quality drop, on the personal workload and on public suites (E5).
2. Dollars per successful agent task and task success rate, versus always-frontier (E7).
3. Local serving throughput, goodput at a latency target, fully loaded $/M tokens and joules per token for each vLLM configuration (E2–E4).
4. The monthly token volume at which self-hosting beats a hosted API for the same open model (E9).
5. Gateway overhead per request at p50 and p99 (E1).
6. Router quality: performance gap recovered, calibration error, and regret versus an oracle (E5).

### 1.4 First users

- The private trading-agents project: 9 Pydantic AI agents across several providers, including an extended-thinking decision agent. Its prompts never leave the machine or enter the repo; only aggregates are published (§16.3).
- The public long-horizon-agents project.
- Any OpenAI- or Anthropic-SDK client.

## 2. Goals, non-goals and success metrics

Switchyard succeeds when an existing agent can switch to it with one config change and then spends measurably less at the same measured quality, with every claim backed by a reproducible run.

### 2.1 Goals

| ID | Goal | Done when |
| --- | --- | --- |
| G1 | Drop-in compatibility | OpenAI and Anthropic SDK clients work by changing only base URL and key, including streaming, tools, structured outputs and reasoning (§5, §6) |
| G2 | Cost-quality routing | Each request is routed on explicit predictions of quality, cost and latency, within budgets and latency targets (§7, §8) |
| G3 | Agent awareness | Sessions, cache-aware stickiness, context fitting, tool-call validation, budget leases, approvals and loop protection all work (§9, §11) |
| G4 | Efficient local inference | Benchmarked vLLM configs, a VRAM planner, model residency and latency models fitted from measurements (§10) |
| G5 | Measurement | Evals and benchmarks produce reproducible reports with confidence intervals (§14, §15) |
| G6 | Governance and safety | Budgets that never overspend, approvals, a tamper-evident audit log, and privacy routing (§11, §16) |
| G7 | Operability | Explainable decisions, metrics and traces, hot config reload, graceful failure (§12, §13) |

### 2.2 Non-goals

- **Multi-tenant SaaS, horizontal scaling or high availability.** One process serves one person or small team (ADR 0001, §21.2).
- **Cluster serving.** Kubernetes, disaggregated prefill and decode, and multi-node KV routing (llm-d, NVIDIA Dynamo) are cited, not built. §10 covers one host with one or two GPUs.
- **Being an agent framework.** No planner and no tool execution, except the AgentLoop benchmark runner (§14.1).
- **Full provider API coverage.** Out of scope: image and audio generation, Realtime, Assistants, files, fine-tuning APIs. The OpenAI Responses API as an inbound format is a stretch task in M2.
- **Training models from API outputs.** Never, because provider terms restrict it (§16.6). The optional LoRA milestone (M17) trains only on outputs from open-weight models that verifiers accepted.
- **A polished web UI.** Admin pages are functional HTML. Metrics live in Grafana.

### 2.3 Success metrics

These are targets, not promises. Every result is published as measured, including misses (§15.2).

| Metric | Target | Experiment |
| --- | --- | --- |
| Added gateway latency at 64 concurrent streams | Embeddings cached or off: p50 ≤ 3 ms, p99 ≤ 15 ms. Uncached embeddings: p50 ≤ 10 ms, p99 ≤ 40 ms | E1 |
| Routing decision time, embedding excluded | p99 ≤ 10 ms | E1 |
| SDK conformance suite (§20.4) | 100% pass for OpenAI and Anthropic SDKs | M2 |
| Cost saved versus always-frontier at a quality drop of 2 points or less (upper 95% bound) | 40% or more on the personal workload | E5 |
| Router versus baselines | Beats random routing and every single model on the cost-quality curve, with confidence intervals | E5 |
| Calibration of predicted quality | Expected calibration error of 0.05 or less per model | E5 |
| Budget overspend with 200 concurrent requests | Exactly $0 above the limit, property-tested | M12 |
| Agent tasks | Cost per successful task at least 30% below always-frontier, at a success-rate drop of 3 points or less | E7 |
| Local serving | Highest concurrency that meets TTFT ≤ 1 s and TPOT ≤ 50 ms, per config (hardware-dependent, no fixed target) | E2 |
| Semantic cache false hits | 0.5% or less on the near-miss set at the chosen threshold | E10 |
| Reproducibility | Every README number regenerates with one command, within its stated noise band | M18 |

## 3. Background and prior art

Routing research and LLM gateways each solve half the problem: research routers predict quality but ignore caching, queues and budgets, and gateways handle traffic but route by static rules. Switchyard joins the two and measures the result.

### 3.1 What we borrow

| Work | What it is | What Switchyard takes |
| --- | --- | --- |
| [RouteLLM](https://arxiv.org/abs/2406.18665) (LMSYS, ICLR 2025) | Learned routers between a strong and a weak model, trained on preference data | The matrix-factorization router and the APGR and CPT metrics (§14.7) |
| [RouterBench](https://arxiv.org/abs/2403.12031) (Martian, 2024) | Over 30,000 prompts with precomputed responses, costs and correctness for 11 models ([dataset](https://huggingface.co/datasets/withmartian/routerbench)) | Zero-cost data for building and testing routers before any API spend |
| [FrugalGPT](https://arxiv.org/abs/2305.05176) (2023) | LLM cascades with a learned answer scorer | Cascades: try cheap, verify, escalate (§7.7) |
| [AutoMix](https://arxiv.org/abs/2310.12963) (2023) | Cascades driven by the small model verifying itself | Self-verification as one confidence signal |
| [Hybrid LLM](https://arxiv.org/abs/2404.14618) (ICLR 2024) | Router that predicts the quality gap between a small and a large model | Predicting the gap, with a tunable threshold |
| [Cascade routing](https://arxiv.org/abs/2410.10347) (ICML 2025) | Unifies routing and cascading, optimal under good quality estimates | Re-deciding after each failed cascade step |
| [CARROT](https://arxiv.org/abs/2502.03261) (2025) | Router that predicts both cost and accuracy per model; minimax optimal | Predicting each model's output length, not just its quality |
| [vLLM Semantic Router](https://vllm.ai/blog/semantic-router) (2025) | Intent classifier that routes requests and decides when to turn reasoning on | A task-type classifier, and reasoning effort as a routing choice |
| llm-d ([KV-cache-aware routing](https://developers.redhat.com/articles/2025/10/07/master-kv-cache-aware-routing-llm-d-efficient-ai-inference)) and NVIDIA Dynamo | Schedulers that place requests on vLLM replicas by prefix-cache hits and load | A single-host version of prefix-aware, queue-aware scoring (§10.6) |
| [LiteLLM](https://github.com/BerriAI/litellm), [OpenRouter](https://openrouter.ai/docs), [TensorZero](https://github.com/tensorzero/tensorzero) | Gateways with one API across providers, fallbacks, virtual keys and spend tracking; TensorZero adds feedback-driven experiments | Virtual keys, fallback chains, and feedback joined to requests |
| [Cloud vs on-premise inference economics](https://arxiv.org/abs/2607.13080) (2026) | Case study where a 99.3% prompt-cache hit rate made an API cheaper per token than an on-premise GPU slice | The rule that cost models must price caching and utilization, not list prices |
| [GuideLLM](https://github.com/vllm-project/guidellm) and `vllm bench serve` | Load testers that report TTFT, TPOT, ITL and goodput at latency targets | The serving-benchmark harness (§15) |

### 3.2 What is new here

These are the claims the write-up (M18) makes, each backed by an experiment.

1. **One cost model for APIs and GPUs.** API calls are priced with each model's own cache rules. Local calls are priced at marginal cost plus a congestion price from the live queue. The cost that drives decisions is kept apart from the cost used for accounting (§8).
2. **Stickiness from economics.** A session stays on its model exactly when the warm prompt cache saves more than switching would gain. There is no hand-tuned stickiness rule (§7.8).
3. **Budgets as constraints.** Pacing adjusts a cost weight like a Lagrange multiplier, reservations make overspend impossible under concurrency, and leases and approvals bound long agent runs (§8.6, §11).
4. **An evaluation-gated router lifecycle.** Counterfactual replay preview, then shadow, then canary, then gated promotion, with off-policy estimates from logged propensities (§11.6, §14.8).
5. **Cache-stable context fitting.** Long histories are compacted at fixed, append-only checkpoints, so fitting a small model's window does not break prompt caching (§9.3).
6. **Testable without GPUs or keys.** Fake models with planted skills let every router, budget and cascade test run offline, and assert that learning recovers the planted structure (§10.7, §20).

## 4. Architecture

Switchyard is one async Python process: requests flow through ingress, guards, routing, governance and execution, while an offline loop of evals, training and replay improves the router and each new version goes live only after it passes every gate.

```mermaid
flowchart TB
  C["Clients: agents and any OpenAI or Anthropic SDK client"] --> I
  subgraph REQ["Request path"]
    I["1 Ingress: authenticate, parse into one canonical request"] --> G["2 Guards, session and cache: admission, rate limits, loop guard, PII check, session state, exact and semantic cache"]
    G --> R["3 Router: features, hard constraints, predicted quality, cost and latency; the policy picks"]
    R --> V["4 Governance: reserve worst-case cost on every budget; approvals and leases"]
    V --> X["5 Execution: translate, cache hints, retry or fall back; cascades and verifiers"]
  end
  X --> LB["Local backends: vLLM with queue and KV metrics, sleep and wake; llama.cpp on CPU"]
  X --> AP["Frontier APIs: Anthropic, OpenAI, Gemini; OpenRouter for hosted open models"]
  X --> FK["Fake backends: planted skills and a load model, so tests need no GPU or keys"]
  REQ -- records --> LED["Ledger and telemetry: SQLite ledger, Prometheus metrics, OpenTelemetry traces"]
  LED --> OFF["Offline learning loop: matrix evals, train predictors, replay, shadow, canary, gates, then automatic promotion"]
  OFF -- promote --> R
```

The request path runs down the left. Every stage writes to the ledger; the offline loop turns those records into a candidate router, and only a gated promotion changes live routing.

### 4.1 Components

| Component | Package | Responsibility |
| --- | --- | --- |
| Ingress | `switchyard.api` | HTTP server, authentication, inbound OpenAI and Anthropic formats, SSE streaming, admin and UI routes |
| Core | `switchyard.core` | Canonical types, IDs, hashing, injected clock and RNG, typed errors |
| Privacy | `switchyard.privacy` | PII detection, sensitivity levels, redaction |
| Context | `switchyard.context` | Tokenizers, token estimates, embeddings, context fitting, compaction, session state |
| Cache | `switchyard.cache` | Exact and semantic response caches with guards |
| Routing | `switchyard.routing` | Features, constraints, quality predictors, latency estimates, policies, stickiness, decision traces |
| Cost | `switchyard.cost` | Model catalog and prices, cost estimates, output-length prediction, accounting |
| Governance | `switchyard.governance` | Budgets, reservations, pacing, approvals, leases, policy lifecycle, audit log |
| Execution | `switchyard.execution` | Dispatch, cascade runner, verifiers, response validation |
| Reliability | `switchyard.reliability` | Timeouts, retries, circuit breakers, rate limits, admission control, hedging, loop guard |
| Providers | `switchyard.providers` | Adapters, request translation, usage normalization, fake providers |
| Local fleet | `switchyard.local` | Backend health and metrics, latency model, VRAM planner, residency, capacity control, launcher |
| Telemetry | `switchyard.telemetry` | Ledger, Prometheus metrics, OpenTelemetry traces, structured logs |
| Evals | `switchyard.evals` | Datasets, matrix runner, scorers, judge, statistics, router evaluation, replay, off-policy estimates, reports |
| Training | `switchyard.training` | Router and length-model training, optional LoRA fine-tuning |
| Bench | `switchyard.bench` | Gateway-overhead, serving, energy and break-even benchmarks |
| Simulator | `switchyard.sim` | Trace-driven discrete-event simulation of routing under load |
| AgentLoop | `switchyard.agentloop` | Deterministic tool environment, tasks, graders, reference agent loop |
| CLI | `switchyard.cli` | The `switchyard` command (§17.7) |

Imports follow the layers in §17.3, and an import-linter contract in CI enforces them (§17.5).

### 4.2 Request lifecycle

1. **Ingress.** Authenticate the key and resolve the app. Parse the inbound format into a `CanonicalRequest`, assign a ULID request ID, and read routing controls (§5.3).
2. **Guards.** Apply admission control and size limits (§12.5), per-key rate limits (§12.4) and the loop guard (§12.8). Run the PII detector, which can raise sensitivity to private (§16.3).
3. **Session.** Resolve the session ID, explicit or derived, and load its state (§9.5).
4. **Cache lookup.** Try the exact cache, then the semantic cache if the app enabled it (§9.6). A hit returns at once and is still logged.
5. **Features.** Build token estimates per candidate tokenizer, the task type, the prompt embedding, tool and schema flags, and session statistics (§7.2).
6. **Constraints.** Remove candidates that lack a needed capability, cannot fit the context even after allowed fitting, break the privacy rule, are unhealthy or rate-limited, are unpriced, or are excluded by the app (§7.4).
7. **Predict.** For each remaining candidate, estimate quality, cost (cache-aware, §8.3–§8.4) and latency (queue-aware, §10.5).
8. **Decide.** The policy picks one model or a cascade plan and writes a decision trace naming every candidate and every reason (§7.6, §7.10).
9. **Govern.** Reserve the worst-case cost against every budget in scope. Then proceed, degrade to a cheaper feasible model, or require approval (§11).
10. **Execute.** Apply any context transform, translate to the provider format with cache hints, and send it with timeouts, retries and fallbacks. Stream to the client, or buffer when a cascade must verify first (§12).
11. **Verify.** Validate JSON and tool calls against their schemas and score confidence. Escalate along the cascade if needed (§7.7).
12. **Settle.** Turn real usage into real cost, settle the reservation, and update session cache state, caches, rate-limit trackers and latency statistics.
13. **Record.** Write ledger rows, metrics and spans, and return `x-switchyard-*` headers (§5.4, §13).
14. **Later.** Sampled judge audits run in the background, feedback joins by request ID, and a nightly export feeds training (§14.8).

### 4.3 Process model

- One process and one asyncio event loop on uvloop, served by uvicorn with exactly one worker. Budgets, reservations, sessions and rate limits are exact because they live in this one process, with budget events written before dispatch and everything else written behind to SQLite (ADR 0001, ADR 0005).
- CPU-bound work runs off the loop: embeddings and long tokenization in a thread pool, router training and evals in separate CLI processes.
- Background tasks, each with its own interval and an error boundary that logs and restarts it:

| Task | Interval | Purpose |
| --- | --- | --- |
| Backend metrics scraper | 1 s | Read vLLM and llama.cpp `/metrics` for queue depth and KV-cache use (§10.4) |
| Health prober | 5 s | Probe backend health and feed circuit breakers (§12.3) |
| Ledger writer | 250 ms or 500 rows | Batch-insert ledger rows (§13.1) |
| Pacing controller | 60 s | Update each app's cost weight against its budget curve (§8.6) |
| Session sweeper | 60 s | Expire idle sessions and stale cache state (§9.5) |
| Approval expirer | 10 s | Expire timed-out approvals and leases (§11.3) |
| Config watcher | on change | Validate and atomically swap config (§18.1) |
| Residency manager | 5 s | Sleep or wake local models when enabled (§10.8) |
| Judge auditor | continuous, budgeted | Judge a sample of live responses (§14.8) |
| Pre-compaction | on demand | Compact sessions predicted to cross `compact_at` within two turns (§9.3) |
| Daily jobs | daily, 03:00 local time | Export, retention and vacuum (§13.7), the daily summary and the audit anchor (§11.7) |

## 5. API surface

Switchyard speaks OpenAI Chat Completions and Anthropic Messages on one port (default `127.0.0.1:8088`), takes routing controls in an optional `switchyard` request field or `x-switchyard-*` headers, and explains every response through headers and a trace endpoint.

### 5.1 Endpoints

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| POST | `/v1/chat/completions` | client key | OpenAI Chat Completions, streaming and non-streaming |
| POST | `/v1/messages` | client key | Anthropic Messages, streaming and non-streaming |
| POST | `/v1/messages/count_tokens` | client key | Anthropic-style token count, estimated per §9.1 |
| GET | `/v1/models` | client key | Virtual and concrete models the key may use |
| GET | `/v1/requests/{id}` | client key | Decision trace and cost for one of this key's requests |
| POST | `/v1/feedback` | client key | Attach a label or score to a past request (§5.8) |
| POST | `/v1/leases` | client key | Open a budget lease for an agent run (§11.4) |
| GET | `/v1/leases/{id}` | client key | Lease status and spend |
| POST | `/v1/leases/{id}/close` | client key | Close a lease and release unspent funds |
| GET | `/v1/approvals/{id}` | client key | Poll an approval this key triggered |
| GET | `/healthz` | none | Liveness |
| GET | `/readyz` | none | Ready when config is loaded, the database is writable and at least one backend is healthy |
| GET | `/metrics` | optional bearer token | Prometheus metrics (§13.2) |
| any | `/admin/...` | admin key | Admin API (§5.7) |
| GET | `/ui/...` | admin session | Admin pages (§13.6) |

The OpenAI route MUST accept the parameters it can serve: `messages`, `tools`, `tool_choice`, `parallel_tool_calls`, `response_format` (`json_object`, `json_schema`), `stream`, `stream_options.include_usage`, `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `stop`, `seed`, `logprobs`, `top_logprobs`, `reasoning_effort`, `user`, `metadata` and `prompt_cache_key`. `n` greater than 1, up to `reliability.limits.max_n` (default 16), is served by asking for each answer as a request of its own, the first routed as usual and the rest pinned to the model that served it, and merging them into numbered choices. Unsupported parameters return 400 naming the parameter, rather than being dropped silently.

The Anthropic route MUST accept `system`, `messages`, `tools`, `tool_choice`, `max_tokens`, `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`, `thinking`, `metadata` and `cache_control`, both top-level and per block.

### 5.2 Models

- **Concrete models** have catalog IDs `<namespace>/<model>`, each bound to a provider in config (§18.3), for example `anthropic/claude-sonnet-5-5`, `local/qwen3.8-27b` or `fake/small`. Asking for one pins the request: the router is skipped, but guards, governance and the ledger still apply.
- **Virtual models** route:

| Virtual model | Behavior |
| --- | --- |
| `switchyard/auto` | The app's default policy |
| `switchyard/economy` | Cheapest model that meets the app's quality floor |
| `switchyard/quality` | Highest predicted quality within the request's cost cap |
| `switchyard/private` | Local backends only; sets sensitivity to private |

- **Aliases** let unmodified agents be routed. An alias maps a client-facing name, such as `claude-sonnet-5-5`, to a virtual model, with the matching concrete model as the reference, so the quality floor becomes “within `quality_margin` of what the client asked for” (§7.6). Aliases are opt-in per app.

### 5.3 Routing controls

Clients send controls in a top-level `switchyard` object in the request body, through `extra_body` in both SDKs, or as headers. Switchyard strips the object before forwarding upstream. Unknown fields return 400, so typos fail loudly.

| Field | Header | Type | Default | Meaning |
| --- | --- | --- | --- | --- |
| `policy` | `x-switchyard-policy` | string | app default | Named policy (§7.6) |
| `task` | `x-switchyard-task` | string | inferred | Task type (§7.3) |
| `role` | `x-switchyard-role` | string, up to 100 characters | recognized (§7.2) | The kind of work, such as 'planner', which names the prompt family |
| `session_id` | `x-switchyard-session` | string | derived | Session key (§9.5) |
| `quality_floor` | `x-switchyard-quality-floor` | float 0–1 | app default | Minimum predicted acceptability |
| `reference_model` | `x-switchyard-reference-model` | string | the aliased model | Floor becomes this model's predicted quality minus `quality_margin` |
| `quality_margin` | none | float | 0.02 | Allowed drop below the reference model |
| `max_cost_usd` | `x-switchyard-max-cost-usd` | float | app default | Cap on estimated cost per request |
| `latency_slo_ms` | `x-switchyard-latency-slo-ms` | int | app default | TTFT target when streaming, end-to-end otherwise |
| `sensitivity` | `x-switchyard-sensitivity` | `public`, `internal`, `private` | app default | Privacy level (§16.3) |
| `allow_context_transform` | none | bool | app default, false | Allow context fitting (§9.2) |
| `cascade` | none | `auto`, `off`, `force` | `auto` | Cascade behavior (§7.7) |
| `cache` | none | `default`, `off`, `exact`, `semantic` | `default` | Response cache mode (§9.6) |
| `lease_id` | `x-switchyard-lease` | string | none | Draw from a lease (§11.4) |
| `approval_id` | `x-switchyard-approval-id` | string | none | Retry after an approval (§11.3) |
| `approval_wait_s` | none | int 0–300 | 0 | Hold the request open while an approval is pending |
| `dry_run` | `x-switchyard-dry-run` | bool | false | Return the decision without calling a model |
| `include_trace` | none | bool | false | Add the trace object to a non-streaming response |
| `tags` | none | map of string to string, up to 8 keys | empty | Labels for analytics; a `family` tag names the prompt family when `role` does not (§7.2) |

`x-switchyard-app` overrides the app only when the key allows it. Precedence, highest first: body field, header, key defaults, app defaults, global defaults.

A request may raise `sensitivity` above its app's level, never lower it. It may narrow caching (`off`, `exact`), but it cannot turn on semantic caching for an app that keeps it off.

### 5.4 Response metadata

Every response carries these headers. Streaming responses send them before the first byte, so cost is not among them; streaming clients read cost from `GET /v1/requests/{id}`.

| Header | Example | Notes |
| --- | --- | --- |
| `x-switchyard-request-id` | `01JDQ8V6X3K9M2T4R7B1C5N0PZ` | ULID |
| `x-switchyard-model` | `local/qwen3.8-27b` | The model that answered; for a stream, the model it started on |
| `x-switchyard-provider` | `vllm-main` | Backend ID |
| `x-switchyard-policy` | `balanced@3f2a91c` | Policy name and version hash |
| `x-switchyard-router` | `knn@v4` | Quality predictor and version |
| `x-switchyard-cache` | `miss` | `miss`, `exact` or `semantic` |
| `x-switchyard-cascade-steps` | `2` | Non-streaming only |
| `x-switchyard-cost-usd` | `0.000412` | Non-streaming only |
| `x-switchyard-degraded` | `budget_local_only` | Present only when a rule degraded the choice |

`x-switchyard-degraded` takes one of `approval_avoided`, `budget_cascade_cut`, `budget_local_only`, `floor_unmet`, `floor_unproved`, `relaxed_cost_cap` or `relaxed_latency`.

With `include_trace`, a non-streaming response gets a top-level `switchyard` object (both SDKs keep unknown fields; the OpenAI SDK exposes it as `resp.model_extra["switchyard"]`). It holds `request_id`, `decision` (the trace in §7.10), `cost_usd`, `cost_breakdown`, `attempts`, `cascade` and `context_transforms`. A `dry_run` returns `{"object": "switchyard.decision", "switchyard": {...}}` with status 200.

### 5.5 Authentication and keys

- Client keys are `syk_` followed by 43 base64url characters (256 random bits). Only HMAC-SHA256(pepper, key) is stored, with the pepper in `SWITCHYARD_KEY_PEPPER`.
- A key record holds an ID, name, default app, allowed apps, allowed model globs, budget IDs, scopes (`chat`, `feedback`, `leases`, `admin`), and created and revoked times.
- Both `Authorization: Bearer <key>` (OpenAI SDK) and `x-api-key: <key>` (Anthropic SDK) are accepted.
- `/admin/*` and the UI need a key with the `admin` scope.
- `auth.mode: none` is allowed only when the server binds to a loopback address; config validation refuses it otherwise.

### 5.6 Errors

OpenAI routes return `{"error": {"message", "type", "param", "code"}}`. Anthropic routes return `{"type": "error", "error": {"type", "message"}, "request_id"}`, as Anthropic does. Both add a `switchyard` object with details such as `approval_id`, `budget_id`, `retry_after_s` and per-model elimination reasons.

| Status | Code | When | Anthropic route |
| --- | --- | --- | --- |
| 400 | `invalid_request` | Malformed body, unknown `switchyard` field, unsupported parameter | 400 `invalid_request_error` |
| 401 | `invalid_api_key` | Missing or invalid key | 401 `authentication_error` |
| 402 | `budget_exhausted` | Hard budget limit reached and no cheaper feasible model | 402 `billing_error` |
| 402 | `lease_exhausted` | Lease closed, expired or spent | 402 `billing_error` |
| 403 | `model_not_allowed` | Key may not use the model or app | 403 `permission_error` |
| 403 | `approval_required` | An approval rule fired; body has `approval_id`, estimated cost and poll URL | 403 `permission_error` |
| 403 | `loop_detected` | The loop guard fired (§12.8); continuing needs an approval or a new lease. Not 429, because SDKs retry 429 on their own | 403 `permission_error` |
| 404 | `not_found` | Unknown model, lease or request | 404 `not_found_error` |
| 413 | `request_too_large` | Over the size limits (§12.5) | 413 `request_too_large` |
| 422 | `no_feasible_model` | Constraints removed every candidate; body lists the reason per model | 422 `invalid_request_error` |
| 429 | `rate_limited` | Key rate limits; sets `Retry-After` | 429 `rate_limit_error` |
| 502 | `upstream_error` | Provider error after retries and fallbacks | 502 `api_error` |
| 503 | `overloaded` | Admission control shed the request; sets `Retry-After` | 529 `overloaded_error` |
| 504 | `upstream_timeout` | Timed out after retries | 504 `timeout_error` |

### 5.7 Admin API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/admin/decisions` | List decisions, filtered by `app`, `model`, `since`, `limit` |
| GET | `/admin/decisions/{request_id}` | Full trace with attempts and the stored payload |
| GET | `/admin/approvals` | List approvals, filtered by `status` |
| POST | `/admin/approvals/{id}/approve` | Approve, optionally as a standing rule with scope, cap and expiry |
| POST | `/admin/approvals/{id}/deny` | Deny with a note |
| GET, PUT | `/admin/budgets`, `/admin/budgets/{id}` | Read or change budgets; changes are audited |
| GET | `/admin/policies` | Policy and router versions and their stage |
| POST | `/admin/policies/{name}/preview` | Replay a candidate on recent traffic (§11.6) |
| POST | `/admin/policies/{name}/stage` | Move a version to shadow or canary, with the canary's traffic share (§11.6) |
| POST | `/admin/policies/{name}/promote` | Promote; needs passed gates, plus a human approval in manual mode |
| POST | `/admin/policies/{name}/rollback` | Return to the previous version at once |
| GET | `/admin/backends` | Health, breaker state, queue depth, residency |
| POST | `/admin/backends/{id}/sleep`, `/admin/backends/{id}/wake` | Manual residency control (§10.8) |
| GET, POST, DELETE | `/admin/keys` | List, create and revoke keys |
| POST | `/admin/cache/flush` | Flush a cache type, optionally for one app |
| GET | `/admin/sessions/{id}` | Session state |
| POST | `/admin/config/reload` | Validate and reload config |
| GET | `/admin/audit/verify` | Verify the audit hash chain (§11.7) |

### 5.8 Feedback

`POST /v1/feedback` takes `{"request_id", "label", "score", "source", "reason", "comment"}`. `label` is `accept`, `reject` or `partial`; `score` is optional, from 0 to 1; `source` is `user`, `app`, `verifier` or `judge`; `reason` is a short code such as `json_parse_failed`. It is idempotent per (request ID, source) and returns 404 for requests the key does not own. Agents SHOULD report downstream failures this way: a parse error in the agent is the cheapest label there is. The gateway's own implicit rejects (§14.8) use the source `implicit`, which clients cannot send.

### 5.9 Examples

OpenAI SDK, with a JSON schema and a trace:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="syk_...")
resp = client.chat.completions.create(
    model="switchyard/auto",
    messages=[{"role": "user", "content": "Extract the ticker and sentiment as JSON: ..."}],
    response_format={"type": "json_schema", "json_schema": {"name": "signal", "schema": SIGNAL_SCHEMA}},
    extra_body={"switchyard": {"task": "extract", "session_id": "digest-2026-11-29", "include_trace": True}},
)
print(resp.model_extra["switchyard"]["decision"]["plan"]["model"])
```

Anthropic SDK (its base URL has no `/v1`; the SDK appends `/v1/messages`):

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8088", api_key="syk_...")
msg = client.messages.create(
    model="switchyard/auto", max_tokens=1024,
    messages=[{"role": "user", "content": "Summarize today's filings."}],
    extra_headers={"x-switchyard-session": "run-42"},
)
```

Pydantic AI, as the trading agents use it (check class names against the installed version):

```python
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

model = OpenAIChatModel("switchyard/auto", provider=OpenAIProvider(base_url="http://127.0.0.1:8088/v1", api_key="syk_..."))
agent = Agent(model)
```

A dry run from the shell:

```bash
curl -s http://127.0.0.1:8088/v1/chat/completions \
  -H "Authorization: Bearer $SWITCHYARD_KEY" -H "Content-Type: application/json" \
  -d '{"model":"switchyard/auto","messages":[{"role":"user","content":"What is 17*23?"}],"switchyard":{"dry_run":true}}'
```

## 6. Canonical data model and provider adapters

Every request is translated once into a canonical form that can represent everything both inbound formats express, and every provider adapter translates out of it, so N inbound formats and M providers need N + M translators instead of N × M.

### 6.1 Canonical types

Pydantic v2 models in `switchyard.core.types`, frozen where practical. This sketch fixes the fields; validators and helpers are left to the implementation.

```python
Role = Literal["system", "developer", "user", "assistant", "tool"]

class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str
    cache_breakpoint: bool = False          # a client asked to cache up to here

class ImagePart(BaseModel):
    type: Literal["image"] = "image"
    source: Literal["url", "base64"]
    media_type: str | None = None
    data: str

class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str                          # raw JSON text exactly as the model produced it

class ToolResultPart(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    content: list[TextPart | ImagePart]
    is_error: bool = False

class ReasoningPart(BaseModel):
    type: Literal["reasoning"] = "reasoning"
    origin_provider: str                    # e.g. "anthropic"
    origin_model: str
    text: str | None = None
    opaque: dict[str, Any] | None = None    # signature, redacted or encrypted data; passed back verbatim

Part = TextPart | ImagePart | ToolResultPart | ReasoningPart

class SystemBlock(BaseModel):
    role: Literal["system", "developer"] = "system"
    parts: list[TextPart]

class Message(BaseModel):
    role: Role
    parts: list[Part]
    tool_calls: list[ToolCall] = []

class ToolSpec(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, Any]              # JSON Schema
    strict: bool = False

class GenerationParams(BaseModel):
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop: list[str] = []
    seed: int | None = None
    tool_choice: ToolChoice = Field(default_factory=ToolChoice.auto)
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None   # text, json_object or json_schema (+ name, schema, strict)
    reasoning: ReasoningConfig | None = None        # effort low/medium/high, or a token budget
    logprobs: int | None = None                     # top-k logprobs wanted, None for off

class CanonicalRequest(BaseModel):
    request_id: str                         # ULID
    received_at: datetime
    app: str
    key_id: str
    inbound: Literal["openai_chat", "anthropic_messages"]
    requested_model: str
    system: list[SystemBlock]               # leading system and developer messages, in order
    messages: list[Message]
    tools: list[ToolSpec] = []
    params: GenerationParams
    stream: bool
    controls: RoutingControls               # the fields of section 5.3
    cache_hints: CacheHints                 # prompt_cache_key, top-level cache_control, TTL wishes
    metadata: dict[str, str] = {}

class Usage(BaseModel):
    input_tokens: int                       # ALL prompt tokens, cached and written included
    cached_input_tokens: int = 0            # read from a prompt cache
    cache_write_tokens: int = 0             # written to a prompt cache
    cache_write_ttl: str | None = None      # "5m", "1h", "30m", ...
    output_tokens: int                      # includes reasoning tokens
    reasoning_tokens: int = 0
    estimated: bool = False                 # True when the provider gave no usage

class CanonicalResponse(BaseModel):
    id: str
    model: str                              # concrete model ID that produced it
    backend_id: str
    message: Message                        # role "assistant"
    finish_reason: Literal["stop", "length", "tool_calls", "content_filter", "error", "cancelled"]
    usage: Usage
    timings: Timings                        # queue_ms, ttft_ms, total_ms
    provider_request_id: str | None = None
    logprobs: list[TokenLogprob] | None = None

StreamEvent = TextDelta | ToolCallDelta | ReasoningDelta | UsageEvent | Finish | StreamError
```

Invariants, each enforced by a validator and a property test (§20.5):

- `cached_input_tokens + cache_write_tokens <= input_tokens`.
- `reasoning_tokens <= output_tokens`.
- Every `ToolResultPart.tool_call_id` matches an earlier `ToolCall.id`, and every tool call in a turn that is not the last has a result.
- `system` holds the leading system and developer messages, in order. Later ones stay in `messages` with their own role, so round trips stay lossless; adapters for providers without mid-conversation system messages turn them into user text prefixed `[system note]` and record the transform.

### 6.2 Adapter interface

```python
class ProviderAdapter(Protocol):
    id: str
    kind: Literal["openai_compat", "openai_responses", "anthropic", "fake"]

    async def complete(self, req: ProviderRequest, deadline: Deadline) -> CanonicalResponse: ...
    def stream(self, req: ProviderRequest, deadline: Deadline) -> AsyncIterator[StreamEvent]: ...
    async def health(self) -> HealthStatus: ...
    def capabilities(self, model: str) -> ModelCapabilities: ...
    async def count_tokens(self, req: ProviderRequest) -> int | None: ...   # exact count when cheap, else None
```

A `ProviderRequest` is a `CanonicalRequest` after context fitting, with the upstream model name, the cache plan (§9.4) and the `max_output_tokens` the reservation allows (§11.2). `ModelCapabilities` holds `context_window`, `max_output_tokens`, `tools` (`none`, `single`, `parallel`), `structured_output` (`native`, `tool_emulation`, `prompt_only`), `vision`, `reasoning` (`none`, `effort`, `budget`), `logprobs`, `prompt_cache` (`none`, `automatic`, `explicit`), `streaming_usage` and `sampling`, which is false for a model that accepts only its default temperature and top_p. Capabilities come from the model catalog (§8.2, §18.1), never from guesses at runtime.

### 6.3 Translation rules

| Concept | OpenAI Chat | Canonical | Anthropic Messages |
| --- | --- | --- | --- |
| System prompt | `system` or `developer` messages | `system` list | Top-level `system` |
| User content | string, or `text` and `image_url` parts | `TextPart`, `ImagePart` | `text` and `image` blocks |
| Tool calls | `tool_calls[].function.{name, arguments}` with `id` | `ToolCall` with raw `arguments` | `tool_use {id, name, input}` with `input` parsed from `arguments` |
| Tool results | `role: tool` with `tool_call_id` | `ToolResultPart` in a `tool` message | `tool_result` blocks; consecutive results merge into one `user` message |
| Tool definitions | `tools[].function.{name, description, parameters, strict}` | `ToolSpec` | `tools[].{name, description, input_schema}` |
| Tool choice | `auto`, `none`, `required`, named | `ToolChoice` | `auto`, `none`, `any`, `tool` with a name; current models refuse `any` and `tool`, which become `auto` (`forced_tool_choice` in the catalog) |
| JSON output | `response_format` | `ResponseFormat` | `output_config.format` when the catalog says `native`, as it does for current models; otherwise a forced tool `emit_result` with the schema (`tool_emulation`) on models that accept forced tool use, or an instruction in the system prompt |
| Reasoning | `reasoning_effort` (`none` to `max`, where a model that refuses `none` gets `low`); vLLM returns `message.reasoning` | `ReasoningConfig`, `ReasoningPart` | `thinking {type: adaptive}` with `output_config.effort` on current models, `thinking {type: enabled, budget_tokens}` on older ones; switched off by the `thinking` type that the model takes for it (`reasoning_off` in the catalog), or turned down to the effort `low` on a model that always thinks; `thinking` and `redacted_thinking` blocks with signatures |
| Stop | `stop` | `stop` | `stop_sequences` |
| Max tokens | `max_completion_tokens`, else `max_tokens` | `max_output_tokens` | `max_tokens` (required; set from the reservation) |
| Cache hints | `prompt_cache_key` | `CacheHints.key` | `cache_control`, top-level or per block |
| Finish | `stop`, `length`, `tool_calls`, `content_filter` | same, plus `error`, `cancelled` | `end_turn` and `stop_sequence` map to stop; `max_tokens` to length; `tool_use` to tool\_calls; `refusal` to content\_filter |

Rules:

1. **Tool-call IDs.** Keep an ID when the target accepts it. Otherwise map it to `sy_` plus the first 24 characters of base32(SHA-256(id)), map it back in the response, and keep the map in the session so later turns stay consistent.
2. **Reasoning parts** go back only to the provider and model family that produced them. Otherwise they are dropped and recorded as a `dropped_reasoning` transform. When a provider requires the previous turn's reasoning during tool use, a dropped part makes that provider infeasible for the request (constraint `reasoning_continuity`, §7.4).
3. **Unparseable tool arguments** cannot become an Anthropic `input` object. Repair them with a JSON repair step if the result validates against the tool schema; otherwise that target is infeasible (`tool_args_unparseable`).
4. **Round trips are lossless.** OpenAI to canonical to OpenAI, and Anthropic to canonical to Anthropic, return the same request (property tests, §20.5). Cross-format losses are listed in `src/switchyard/providers/translate/LOSSY.md` and recorded as transforms on each request.
5. **Verify before trusting this table.** Field names change. Before closing M2, check each mapping against the official API reference and fix this table through the changelog (§0.2).

### 6.4 Usage normalization

| Source | `input_tokens` | `cached_input_tokens` | `cache_write_tokens` | `output_tokens` | `reasoning_tokens` |
| --- | --- | --- | --- | --- | --- |
| OpenAI Chat | `prompt_tokens` | `prompt_tokens_details.cached_tokens` | `prompt_tokens_details.cache_write_tokens` on models with explicit caching | `completion_tokens` | `completion_tokens_details.reasoning_tokens` |
| Anthropic | `input_tokens + cache_read_input_tokens + cache_creation_input_tokens` | `cache_read_input_tokens` | `cache_creation_input_tokens`, TTL split from `cache_creation` | `output_tokens` | `output_tokens_details.thinking_tokens` |
| vLLM | `prompt_tokens` | `prompt_tokens_details.cached_tokens` when the server enables prompt token details | 0 | `completion_tokens` | tokens of the parsed reasoning text |
| llama.cpp, Ollama | `prompt_tokens` | 0 unless reported | 0 | `completion_tokens` | 0 |
| OpenRouter | as OpenAI | as OpenAI | as reported | as OpenAI | as reported; its `cost` field is not read (§8.7) |

When usage is missing, for example a stream cut off before its usage chunk, the adapter estimates it with the model's tokenizer and sets `estimated=True`. Estimated usage is shown as such everywhere it appears.

### 6.5 Error normalization

Adapters raise one hierarchy, defined in `switchyard.core.errors`:

| Error | Retry same backend | Fall back | Counts against breaker |
| --- | --- | --- | --- |
| `RateLimited(retry_after_s)` | after the delay, if within the deadline | yes | no |
| `Overloaded` | yes, with backoff | yes | yes |
| `UpstreamServerError` | yes, with backoff | yes | yes |
| `UpstreamTimeout(phase)` where phase is connect, ttft, idle or attempt | connect and ttft only | yes | yes |
| `StreamInterrupted(tokens_sent)` | only if nothing reached the client | only if nothing reached the client | yes |
| `ContextLengthExceeded` | no | yes, to a larger window | no |
| `ContentFiltered` | no | only if the app allows | no |
| `InvalidRequest` | no | no; it is a translation bug, logged loudly | no |
| `AuthFailed` | no | yes; the backend is marked down and an alert fires | yes |

Provider-specific detection, such as a context-length error hidden in a 400 message, lives in one pattern table per adapter with a test for each pattern.

### 6.6 Provider profiles

The `openai_compat` adapter takes a profile that declares base URL, auth header, accepted parameters, usage mapping, extra headers and quirks:

| Profile | Quirks to handle |
| --- | --- |
| `vllm` | Reasoning text in `message.reasoning` (older versions used `reasoning_content`; accept both). Tool calls need the server's tool parser. JSON via `response_format` or `extra_body.structured_outputs`. Exposes `/tokenize`, `/metrics`, `/health` and `/v1/messages` |
| `llamacpp` | `/metrics` needs `--metrics`; tool calls need `--jinja` |
| `ollama` | OpenAI-compatible under `/v1`; no queue metrics; loads models on first use, so the first call is slow |
| `openai` | Prompt caching is automatic or explicit by model generation (§8.2); `prompt_cache_key` improves hit rates |
| `openrouter` | Model names like `vendor/model`; optional attribution headers; returns its own cost, which we do not read (§8.7) |
| `gemini_openai` | Google's OpenAI-compatible endpoint; supports a subset of features, so capabilities come from the catalog |
| `generic` | Any other OpenAI-compatible host, such as Together or Fireworks |

The native `anthropic` adapter sends `x-api-key` and `anthropic-version`, uses beta headers only when the catalog lists them, and passes `cache_control` per the cache plan.

OpenAI's own models go through the `openai_responses` adapter, which speaks OpenAI's Responses API, because the GPT-6 models refuse function tools over Chat Completions unless reasoning is switched off (ADR 0028). It shares the connections of the `openai_compat` adapter and the authentication of the `openai` profile, always sets `store` to false, and records what the format cannot carry, such as stop sequences, as transforms.

### 6.7 Streaming

- Internally a stream is an async iterator of `StreamEvent`. Encoders write OpenAI SSE (`data: {chunk}` lines ending with `data: [DONE]`) or Anthropic SSE (`message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`, `ping`).
- Cross-format streams map deltas by type: text to text, tool-argument deltas to `tool_calls[i].function.arguments` or `input_json_delta`, and reasoning deltas to `thinking_delta` for Anthropic clients. OpenAI-format clients do not get reasoning deltas.
- Switchyard always asks upstream for usage (`stream_options.include_usage` on OpenAI-compatible backends) so it can settle cost, and forwards the usage chunk only if the client asked for it.
- An SSE comment line `: keepalive` goes out after 15 s of silence, which keeps proxies from cutting long reasoning streams. SSE parsers ignore comments.
- Backpressure: a bounded queue sits between the upstream reader and the client writer, and a slow client slows the upstream read.
- Client disconnect cancels the upstream call at once, settles with partial usage (estimated if needed), and logs finish reason `cancelled`.

## 7. Routing engine

The router is a pure function from (request, state snapshot, config, router artifact, seeded RNG) to a plan, so every decision can be replayed and explained, and every policy can be evaluated offline before it touches traffic.

### 7.1 Pipeline

1. **Snapshot.** Capture an immutable view of backend health, queue metrics, session state, budget remaining and each app's cost weight λ. The trace stores the fields used.
2. **Features** (§7.2) and **task** (§7.3).
3. **Constraints** remove infeasible candidates with a reason code each (§7.4).
4. **Predictors** estimate quality (§7.5), cost (§8) and latency (§10.5) for the rest.
5. **Policy** returns a plan: one model, or a cascade (§7.6, §7.7).
6. **Trace** records all of it (§7.10).

The decision path MUST NOT do network I/O. Everything it needs is in the snapshot or in memory. Target: p99 under 10 ms with the embedding excluded, and under 30 ms with an uncached embedding (§2.3).

### 7.2 Features

| Feature | Type | Source |
| --- | --- | --- |
| `input_tokens[m]` | int per candidate | That candidate's tokenizer or calibrated estimate (§9.1) |
| `max_output_tokens` | int or null | Request |
| `n_messages`, `n_turns`, `n_tool_results`, `last_role` | ints, enum | Messages |
| `turn_kind` | `user_turn`, `tool_followup` | `tool_followup` when the last message is a tool result |
| `has_tools`, `n_tools`, `tool_choice` | bool, int, enum | Request |
| `has_schema`, `schema_size` | bool, int | `response_format` |
| `has_images` | bool | Messages |
| `reasoning_requested` | bool | `thinking` or `reasoning_effort` |
| `prompt_family` | string | The request's role, by the name that the client gives it or else as the gateway recognizes it (below) |
| `task`, `task_conf` | enum, float | §7.3 |
| `emb` | float32\[384\] | Embedding of the routing text (below) |
| `lexical` | small float vector | Digit ratio, code fences, math symbols, question marks, log length |
| `session_turns`, `session_model`, `cached_prefix[m]` | int, string, int per candidate | Session state (§9.5) |
| `sensitivity`, `app`, `tags` | enum, string, map | Controls |

The routing text is the first 256 tokens of the system prompt, a blank line, and the first 256 tokens of the last user message. For a `tool_followup` turn, the last tool call's name and the first 128 tokens of its result replace the user message. The default embedder is `BAAI/bge-small-en-v1.5` through fastembed (ONNX, 384 dimensions, CPU), with an LRU cache keyed by text hash. Tests use the download-free `hash` embedder instead (§20.2).

`prompt_family` is the request's role, which is one kind of work of one app, such as the planner of an agent. It matters most for agents, because the statistics of each role carry most of the signal. A client can name the role outright with the `role` control (§5.3), which comes before the `family` tag that did this until M43. Otherwise the gateway goes by the system prompt and the tools. A prompt that it has never seen is a role whose name is the first 12 hex characters of SHA-256 over the system prompt, with its digits masked, and the sorted tool names. Until M43 that was all there was, so a prompt with a customer's name or a written date in it was a new role in every session.

The gateway therefore recognizes a role by what stays the same in the prompts that one app sends with one set of tools (ADR 0056). It compares prompts by their runs of three words, in which numbers count as the same word, and one prompt holds another when it has at least 80% of its runs and lacks nowhere more than five words in a row.

- A prompt that came before keeps its role, so a prompt that never changes keeps its name and, on an older ledger, its labels. A prompt with ten labelled sessions of its own never joins another.
- Two prompts of which each holds the other are one role, which keeps only the runs that both have. It parts into its single prompts again when one of them comes back on the day on which another was there too, because then both are fixed. Once ten prompts have shared it, it is sure. From then on it never parts, and every prompt that holds its text is of it.
- A prompt like no other is a role of its own and waits for a second one like it. Once ten such prompts wait, the text that ten of them share becomes a sure role, and where they share none their tools stand for one. A prompt that comes back and has text of its own leaves for a role of its own, as a fixed prompt should. One with the details of a customer who comes back does so too, because the number of its sessions looks the same, so an app with few customers who come often has to name its roles.

Each prompt text is worked out once, and each prompt of a session keeps the role that it had at first there, because the labels of a session count for the role that its requests had. Only the first and the last thousand words of a prompt are compared. What is kept are hashes with the gateway's own secret as their key, never text, in the `prompt_roles` table (§13.1), for at most 500 roles of an app.

The router learns for each role by itself, so it learns nothing from an app whose prompts look like a new role every time. When more than half of an app's last 50 sessions had a role that was never seen before, the gateway says so and what to do about it, which is to name the role of each request in the `x-switchyard-role` header. It warns once a day in the log, `role.unrecognized`, and shows it in the metric `switchyard_new_roles_ratio` (§13.2), on the admin pages (§13.6) and among the anomalies of the daily summary (§13.7). The first 50 sessions of an app never count as new, because on a new install every role is, so the warning comes with an app's 76th session at the earliest.

### 7.3 Task taxonomy

`extract`, `classify`, `summarize`, `rewrite`, `chat`, `qa`, `reason`, `code`, `plan`, `tool_step`, `judge`, `other`.

A client hint wins. Otherwise a logistic-regression classifier on the embedding predicts the task; below 0.5 confidence it is `other`. Its first training set maps public suites to tasks (GSM8K to `reason`, HumanEval to `code`, IFEval to `chat`, and so on), and personal labels are added from M7 on. The taxonomy has a version, recorded in every trace.

### 7.4 Hard constraints

Checks run cheapest first. Each removed candidate gets exactly one reason code, the first that failed.

| Code | Removes a candidate when |
| --- | --- |
| `not_allowed` | The key or app does not allow it |
| `privacy` | Sensitivity is private and the backend is not local, or internal and the provider is not on the app's list |
| `unpriced` | A paid model has no price in the catalog |
| `capability_tools` | Tools are present and the model has none, or parallel calls are needed and unsupported |
| `capability_schema` | A strict schema is required and the model only supports `prompt_only` |
| `capability_vision` | Images are present and the model has no vision |
| `capability_reasoning` | Reasoning was requested, the model has none, and the app sets `reasoning_required: true`; otherwise the request goes ahead without reasoning, recorded as the transform `reasoning_disabled` |
| `reasoning_continuity` | The provider needs earlier reasoning parts that were dropped (§6.3) |
| `tool_args_unparseable` | Earlier tool arguments cannot be translated (§6.3) |
| `context_overflow` | Input plus output reserve exceeds the window even after allowed fitting (§9.2) |
| `unhealthy` | The circuit breaker is open or the backend is down |
| `rate_limited` | The provider's token bucket cannot admit the request within the latency target |
| `asleep_too_slow` | The local model is asleep and waking it would break the latency target (§10.8) |
| `over_cost_cap` | Estimated cost exceeds `max_cost_usd` |
| `budget_exhausted` | A hard budget in scope is spent and the model costs money |

If nothing survives, the app's `on_no_feasible` setting decides: `error` (422, the default), `relax_cost_cap`, or `relax_latency`. Relaxing is recorded as a reason.

### 7.5 Quality predictors

The target is q(x, m): the probability that model m's answer to request x is acceptable by the app's definition (§14.4). Labels come from the eval matrix (§14.3) and from online signals: verifiers, feedback and judge audits (§14.8).

```python
class QualityEstimate(NamedTuple):
    mean: float        # calibrated probability in [0, 1]
    std: float         # uncertainty
    support: float     # effective number of labels behind it

class QualityPredictor(Protocol):
    name: str
    version: str
    def predict(self, feats: Features, models: Sequence[str]) -> dict[str, QualityEstimate]: ...
```

| Predictor | How it works | When it wins |
| --- | --- | --- |
| `prior` | Beta posterior per (task, model), shrunk toward the model's overall mean (empirical Bayes), and per (family, model) from the family's first label on, with the certainty of the family's own labels, where the labels of one session count as one, which its models share by the steps each answered, and old labels fade; `router.prior` sets all of this (ADR 0044, M40) | Cold start; no embedding needed |
| `knn` | Cosine k-nearest neighbors (k = 32, softmax weights at temperature 0.05) over labeled embeddings, blended with the prior: q = (Σ wᵢyᵢ + κ·q\_prior) / (Σ wᵢ + κ), κ = 4. If the best similarity is below 0.6, the request is flagged out-of-distribution and the prior's weight doubles | Strong, simple baseline; personal workloads with repeated families |
| `logreg` | One L2 logistic regression per model on the PCA-64 embedding, lexical features, task one-hot and family statistics, with isotonic calibration on a held-out fold | Medium data |
| `mlp` | Shared trunk with one sigmoid head per model, trained with masked binary cross-entropy so each item trains only the heads it has labels for; calibrated per head | More data, many models |
| `mf` | RouteLLM-style matrix factorization: s(x, m) = wᵀ(v\_m ⊙ (W e\_x + b)), trained pointwise on acceptance | Comparison with RouteLLM |

When the bootstrap runs with `--structure`, `logreg`, `mlp` and `mf` also read the request's structure, which is how many tools it offers, whether it asks for a schema and how long that is, how many tool results it carries and how many messages it has, and the artifact records that choice (M25).

Router artifacts live in `artifacts/routers/<name>/<version>/` with weights, calibration maps, the training data hash, the taxonomy version and the eval report hash (§11.5). Inference uses numpy only; training dependencies are an optional extra (`switchyard[train]`).

Floors are checked on a lower confidence bound, q\_lcb = mean − z·std with z = 1 by default, so thin evidence cannot pass a floor. What a session's labels count for is worked out from the ledger's rows by one function, when a label arrives, when the gateway starts and after the nightly job, where a step counts when it has a label or had ended by the time the last labelled one began, so a restart changes no estimate (M40). Old labels fade, because a model may get worse when its provider changes it or when we change a prompt, and it may get better as well. Only each model's last `max_labels` session labels on a role count, 30 by default, and none on an answer that was asked for more than `max_age_days` ago, 90 by default, in the sums by role, by task and by model alike, and null sets no limit (ADR 0054). Labels lapse by whole days in UTC, and one also stops counting when its request is pruned (§13.7).

When a role leaves a model because its recent labels got worse, the gateway reports the role, the model and how many of its last sessions the model had solved (ADR 0054). The report is a warning in the log, `role.left_model`, the metrics `switchyard_roles_left_total` and `switchyard_role_left_solved_ratio` (§13.2), and a line among the anomalies of the daily summary (§13.7). The gateway follows the policy's own pick at the first request of each session, where nothing the session did before has a say in it. It remembers the model that the role is on once that model has met the app's floor with at least five labelled sessions of its own on the role, so what a new install only learns about its models is not reported. The role has left the model because it got worse when the policy could still pick the model, but it neither meets the floor nor is likely to any more (§7.6) and has failures among the labels that count. A role that goes to a cheaper model that has become good enough, or whose model is only out for a while, is not reported.

An estimate also says how many labels of its own the role has for the model, where the role is the request's prompt family and task, and how many of those were failures, which §7.6 and §7.9 go by. A model added to the catalog starts from its catalog `quality_prior` per task with a wide variance. It SHOULD get a matrix eval run (§14.3) before it serves traffic.

### 7.6 Policies

A policy maps a decision context to a plan: `Single(model)` or `Cascade(steps, thresholds)`.

| Type | Rule |
| --- | --- |
| `fixed` | One model, with an ordered fallback list |
| `rules` | First matching YAML rule on task, app, tags, family, tools or token ranges picks a model or another policy |
| `utility` | Maximize U(m) (below) among candidates that meet the floor or are likely to |
| `economy` | Cheapest candidate that meets the floor or is likely to, with its expected lateness counted as money |
| `quality` | Highest q among candidates within `max_cost_usd` |
| `ladder` | Candidates sorted by cost; take the first whose q meets its own tuned threshold τₖ (the multi-model form of RouteLLM's threshold router) |
| `cascade` | Run steps and verify (§7.7) |
| `bandit` | Wraps another policy and explores (§7.9) |

The utility policy, which is named `balanced` and was the default until M35 put `economy` in its place (ADR 0049):

```latex
U(m) = \hat q(x,m) \;-\; \lambda_{app}\,\hat c(x,m) \;-\; \mu_{app}\,\hat v(x,m),
\qquad \hat v(x,m) = \frac{\mathbb{E}\left[\max(0,\; L(x,m) - \mathrm{SLO})\right]}{\mathrm{SLO}}
```

Here q is in \[0, 1\], c is in USD, λ is in quality per dollar and is moved by the pacing controller (§8.6), and v is the expected relative overshoot of the latency target, computed from the latency distribution (§10.5). Ties break by lower cost, then by model ID, so decisions are deterministic.

`economy` ranks by the same terms without the quality, because the floor already answers for it, so it picks the lowest c + (μ/λ)·v, which is the cost plus what the lateness is worth in dollars. For models that answer in time that is the cheapest one, and a local model whose queue would break the latency target gives way to a hosted one that keeps it. An app that wants the lowest price however late it comes sets `mu: 0` in a policy of its own.

A model meets a floor when its q\_lcb does, and `router.serving` says what has to be behind that bound (M35). With `proof: any` the catalog's guess is enough, and with `proof: own`, the default, the model also needs labels of its own on the role. A model whose q is at least `start`, 0.80 by default, is likely to meet the floor, and the policy picks the first in its own order of all the models that meet it or are likely to, so a cheaper model that is only likely goes ahead of a dearer one that has proved itself (M39). `start` moves with the app's floor so far that it is never more than 0.05 away from it, and beside a request's own reference model it is the floor itself. A choice that does not meet the floor by those rules is marked `floor_unproved`. When no model is likely either, or `start` is null, the policy picks the highest q and marks `floor_unmet`. An app that sets `floor_strict` always goes by `proof: any`, because a role without a label would otherwise be refused for ever, and gets a 422 when no model meets its floor.

Every app also has a reference model of its own, which is the one that it settles for where no model reaches its floor, and under `economy` the dearest one that the router serves on a guess (M39). `apps.<name>.reference_model` names it, and by default it is the cheapest model whose guess in the catalog reaches `start`, a hosted one before a local one, of those that the request may go to at all. It may serve a role until at least three labels of its own there put even its upper bound, q + z·std, under the floor. From then on a dearer model is likely only with labels of its own on the role. When no model is left that meets the floor or is likely to, the floor drops to `below_reference`, 0.06 by default, under the reference model's q, the policy picks the first in its own order of the models whose q reaches that, and the choice is marked `floor_unmet`, because the app's own floor is still not met. A guess at a dearer model does not come back in with the lower floor, and serves only when the reference model may not and nothing cheaper is near it. So the router no longer climbs from one dear guess to the next where no model is good enough, and it no longer finds a dearer model that would be, which is why an app that wants to pay for one names it. `below_reference: null` leaves the reference model out and puts every model that meets the floor ahead of the likely ones, which is the rule of `v1.2.0` (ADR 0053).

With a request's own reference model r (an alias, or the `reference_model` of §5.3), the floor becomes q(x, r) − `quality_margin`, r stays a candidate unless a hard constraint removes it, and the app's own reference model has no part in it. That is the drop-in promise: an agent that asked for a strong model gets something predicted to be nearly as good, or that model.

### 7.7 Cascades and verifiers

A cascade runs the cheap step, scores its answer, and escalates when the score is under the step's threshold. It is used when the policy is `cascade`, or when `cascade: auto` and the task has a verifier.

| Verifier | Signal | Notes |
| --- | --- | --- |
| `schema` | JSON parses and validates against the schema | A failure scores 0 and always escalates |
| `tool_call` | Tool exists and arguments validate against its schema | Catches invented tools |
| `logprob` | Mean and minimum token log-probability over the answer | Local vLLM and APIs that return logprobs; isotonic-calibrated per (model, task) |
| `self_consistency` | Agreement of 3 samples at temperature 0.7 after answer normalization | Local models only, short-answer tasks |
| `verifier_model` | A small local model's P(“yes”) from logprobs on “Is this answer correct and complete?” | AutoMix-style; budgeted |
| `unit_tests` | Tests pass in the sandbox (§16.4) | Code tasks with tests, mainly evals |
| `trouble` | The answer does not repeat an earlier tool call with the same arguments, the newest tool results report no error, and the conversation's trouble stays under the app's escalation thresholds (§7.11) | Runs on every step of a request with tools; a failure scores 0 and always escalates |

The step score s is a logistic combination of the available signals, fitted on the eval matrix. Thresholds τₖ are tuned on a validation split, either to maximize quality minus λ times cost or to minimize cost at a quality target, and are stored in the router artifact.

After a failed step, the router re-decides among the remaining steps with `failed=[mₖ]` and the step's signals added to the features, as in cascade routing; it may skip a step. Escalated calls send the original request, without the rejected answer, which keeps the prompt-cache prefix intact and avoids anchoring. Planning uses the expected cascade cost:

```latex
\mathbb{E}[c] = c_1 + p_1\left(c_2 + p_{2\mid 1}\,(c_3 + \dots)\right)
```

where pₖ is the escalation rate at step k, estimated from history per (task, family).

With `cascade: auto`, the utility policy also scores a two-step plan: the cheapest candidate whose task has a verifier, then the best single candidate. Its expected quality uses a₁, the step-1 acceptance rate, and π₁, the share of accepted step-1 answers that are truly acceptable, both estimated per (task, family) from the matrix and history:

```latex
\hat q_{casc} = a_1\,\pi_1 + (1 - a_1)\,\hat q_2
```

The plan wins when its utility, using the expected cascade cost and latency, beats every single model's.

A cascade must see the whole answer before it can accept it, so it conflicts with streaming. With `cascade_streaming: buffer`, the accepted answer is replayed to the client as SSE chunks. The default for streaming requests is `skip`: no post-hoc cascade, only the pre-call decision.

### 7.8 Session stickiness

Stickiness is not a rule; it falls out of the cost model. For the session's current model, the shared prefix is probably still in the prompt cache, so its estimated cost and TTFT are lower. For any other model the prefix is uncached and may carry a cache-write premium (§8.3). Three additions keep it stable:

- **Hysteresis.** Switch only if U(new) − U(current) > `switch_margin`, default 0.01, so noise cannot cause flapping.
- **Consistency cost.** An optional per-app `kappa_consistency`, default 0, penalizes changing provider family mid-session.
- **Reasoning continuity** (§7.4).

The expected cached prefix for model m is p\_hit(age) × prefix\_tokens, where age is the time since the session last sent that prefix to m. p\_hit is learned per provider from observed hit rates in age buckets. For explicit-TTL caches it is about 1 inside the TTL and 0 after; for vLLM it comes from prefix-cache hit metrics and KV-cache pressure (§10.4).

### 7.9 Exploration and determinism

- Decisions are deterministic by default. The RNG for a request is seeded with hash(request ID, global seed), so replays reproduce.
- Exploration is opt-in per app (`explore: true`), never for private apps or apps with `floor_strict: true`, and it exists so that a cheap model can earn a role that a dearer one serves. It is drawn once, at a session's first request, and holds for the whole session, because the session's outcome then says something about one model. With probability ε, which is `exploration.epsilon`, 0.10 by default and at most 0.25, the session goes to a model on trial, and otherwise it follows its policy, which has to be of the type `utility` or `economy`. A model can be on trial when it would cost less than the policy's own pick, does not meet the floor (§7.6) and has failed the role fewer than `exploration.max_failures` times, 2 by default, and of those it is the one with the highest q. Only the failures among the labels that still count bar it (§7.5), so a model that failed a role long ago is tried on it again. The session leaves the model it tries for good, and follows its policy from there on, when that model cannot take a request or when the session escalates (§7.11), and a session that had an answer before its app turned exploration on never tries one.
- The propensity is logged exactly for every request, as the chance that the session's one draw leads to the model that was chosen: p(a | x) = (1 − ε)·1\[a is the policy's own pick\] + (ε/k)·1\[a is in the pool\], where k is the number of models the draw could go to, which is one by the rule above. A model of the pool that cannot take a request leaves the pool with its ε/k, which goes to the policy's own pick.
- Only a trial ends after a number of failures. The model that serves a role takes most of its sessions, so any fixed number would in the end remove it, however good it is, and its own q\_lcb already says when it is no longer good enough.
- Exploration has no budget of its own, because a trial is estimated to cost less than the session it stands in for.
- The `bandit` policy (`lin_ts`) is linear Thompson sampling per model on reward r = y − λ·c, with features from the PCA-64 embedding, the task one-hot and log token counts, and the offline predictor as a prior offset. Its posterior updates nightly in batch from the ledger, never in the request path. Propensities come from 200 Monte Carlo draws and are logged. It is enabled only after off-policy estimates (§14.8) show it beats the base policy. The posterior a bandit uses is named by its policy config's `posterior` field, which a nightly draft sets, and without one the bandit ranks like its base policy.

### 7.10 Decision trace and explain

Every decision writes a trace. Illustrative values:

```json
{
  "request_id": "01JDQ8V6X3K9M2T4R7B1C5N0PZ",
  "policy": {"name": "balanced", "type": "utility", "version": "3f2a91c"},
  "router": {"predictor": "knn", "version": "v4", "artifact_sha256": "9b0c..."},
  "snapshot": {"lambda": 38.2, "mu": 0.5, "budget_remaining_usd": {"app:trading": 12.4},
               "backends": {"vllm-main": {"waiting": 3, "kv_cache_usage": 0.62, "breaker": "closed"}}},
  "features": {"task": "extract", "task_conf": 0.91, "prompt_family": "9c1e04b2aa71", "turn_kind": "user_turn",
               "input_tokens": {"local/qwen3.8-27b": 1840, "anthropic/claude-haiku-5-5": 1902}, "has_schema": true},
  "candidates": [
    {"model": "local/qwen3.8-27b", "q": 0.93, "q_std": 0.03, "cost_usd": 0.00002, "latency_p90_ms": 1400, "utility": 0.929, "meets_floor": true, "chosen": true},
    {"model": "anthropic/claude-haiku-5-5", "q": 0.95, "q_std": 0.02, "cost_usd": 0.0031, "latency_p90_ms": 1900, "utility": 0.832, "meets_floor": true},
    {"model": "anthropic/claude-opus-5-5", "eliminated": "over_cost_cap"}
  ],
  "plan": {"type": "single", "model": "local/qwen3.8-27b"},
  "exploration": {"epsilon": 0.0, "propensity": 1.0},
  "transforms": [],
  "reasons": ["highest_utility", "floor_met"],
  "decided_in_us": 812
}
```

`switchyard explain <request_id>` prints the choice and why, the candidate table, each eliminated model's reason, what actually happened (attempts, cascade steps, cost, latency), and the counterfactual cost of always using the reference or frontier model.

### 7.11 Escalating agent sessions

An agent session that starts on a cheap model can show that it is struggling before it fails, so an app may ask the gateway to move such a session to a strong model and keep it there (M28, ADR 0038). The gateway counts trouble signals from each routed request of a session, and nearly all of them come from the conversation the request carries, because an agent sends its whole history every time:

| Signal | Counted from | Default threshold |
| --- | --- | --- |
| `tool_errors` | Tool results that report an error or a timeout, which is an `is_error` flag, a JSON object with an `error`, or text that opens with a failure or says something timed out | 2 |
| `invalid_calls` | Earlier tool calls that named a tool the request does not offer or whose arguments do not fit its schema, where a tool whose schema is itself broken counts for nothing | 1 |
| `repeated_calls` | Tool calls made again with the same name and arguments | 2 |
| `retries` | Requests that repeated the session's previous conversation, or that the gateway retried or sent to a fallback, but not a dry run, a request sent again with its approval, or the extra answers of a request with `n` above one | 2 |
| `steps` | Assistant turns past `expected_steps` times `steps_factor` | 20 times 2 |

Each app sets them under `escalation`, which is off by default, and a threshold left empty turns its signal off. When any signal reaches its threshold, the router puts the strong model first, which is `escalation.model` or, when the app names none, the feasible candidate with the highest predicted quality, with the other feasible models after it as fallbacks and no stickiness, exploration or cascade, and a session that was trying a model (§7.9) stops trying it. The session then holds the strong model, which is the escalation's lease, for `hold_steps` steps or, when that is empty, for the rest of the session, and once a hold ends, trouble is counted again from that point, so the session moves again only on trouble of its own. When the strong model cannot take the request, such as when a budget or its window rules it out, routing goes on as usual and the trace says why.

Everything but `retries` is counted from the request alone, and the decision's trace records the signals, the reasons and the target before it is hashed, so a replay escalates exactly as the original did. An escalation shows in the trace's `escalation` section, which `switchyard explain` prints as a sentence, in the response header `x-switchyard-escalated`, in the `escalation` column of the ledger's decisions, which says why a session moved, that it held, or why it could not, and in the lease summary's `escalations`, which counts each move once. A cascade reads the same signals through its `trouble` verifier (§7.7).

No count of trouble shows a session that ends too early and reports work it never did, which is how a cheap model fails most of AgentLoop's hard tasks, so an app can also have its sessions checked at the moment they end (M33, ADR 0046). A session ends when the model answers a request that offers tools without calling one. With `escalation.finish_check` set, which is off by default, the checking model it names then reads the whole conversation, laid out as `judge_context` lays it out for the judge (§14.4), together with that answer, and says whether everything the agent was asked to do has been done. It knows only what the gateway knows, so its rubrics, which are `finish_v1` and `finish_v2`, name no app and no kind of task. When it finds something undone, or when the answer is empty, which needs no check, the request is routed again to the strong model, the client gets that model's next step in place of the early end, and the session holds the strong model as it does after any other move, with `unfinished` as the reason.

The check runs only when a routed request's answer could end a session that the strong model does not have yet, so a pinned request, a cascade's and a session that already moved are never checked. It can stop an answer only by finding something undone. When the checking model fails, gives no verdict or may not read the session's data, or when the strong model cannot take the request, needs an approval or fails, the first answer goes out and the session goes on as it was. The first answer, the check and the strong model's answer are attempts of the one request, so all three count in its cost and its budgets, and the verdict is a row of `verifier_results`. A stream whose answer may be checked is held back until that answer is whole and then replayed, as an accepted cascade answer is with `cascade_streaming: buffer`.

## 8. Cost model

Routing decisions use the marginal cost of serving a request now, while reports use accounting cost, and keeping the two apart is what makes self-hosting comparable to APIs without fooling anyone.

### 8.1 Principles

- **Decision cost** is what changes if this request goes to this model now: cash for an API call, and for a local GPU the marginal energy plus an optional congestion price.
- **Accounting cost** is what gets reported as spend: cash for APIs, and for local models a share of the fixed GPU cost allocated by GPU-seconds (§8.7).
- Money in the ledger is stored as integer nanodollars (`*_nusd` columns) and computed with integers or `Decimal`, so totals never drift. Floats appear only in router estimates.
- No price is ever invented. A paid model without a catalog price is `unpriced` and cannot be routed to (§7.4).

### 8.2 Model catalog and prices

`catalog/models.yaml` holds one entry per model: prices and cache rules, capabilities (§6.2), tokenizer (§9.1), provider family, cold-start priors and a data-policy note. Each entry carries its own `as_of` date and `source`, and a field its source does not state is `null`, which means unknown and is never guessed:

```yaml
- model: anthropic/claude-sonnet-5-5   # catalog ID: <vendor>/<model>, local/<name> or fake/<name>
  provider_family: anthropic           # for session consistency (§7.8) and same-family judge checks (§14.5)
  as_of: 2026-11-29
  source: <official model and pricing page URLs>
  tokenizer: {kind: heuristic, exact_count: anthropic_count_tokens}   # kinds: hf, tiktoken, heuristic (§9.1)
  capabilities:                        # §6.2; null means unknown, and a constraint that needs it fails
    context_window: null               # fill from the source page
    max_output_tokens: null
    tools: parallel
    structured_output: native
    vision: true
    reasoning: budget
    logprobs: false
    streaming_usage: true
  price:                               # USD per million tokens
    input_per_mtok: null               # fill from the source page; null means unpriced (§7.4)
    output_per_mtok: null
    tiers: []                          # optional long-context tiers: [{above_input_tokens, input_per_mtok, output_per_mtok}]
    batch_discount: null               # fraction off for a batch API, when one exists
    reasoning_billed_as: output
  price_from: {}                       # whole prices announced for a later day, e.g. {2027-01-01: {input_per_mtok: 1.5, output_per_mtok: 7.5}}
  cache:
    mode: explicit                     # none | automatic | explicit
    read_multiplier: 0.05              # Anthropic lists 0.05x for Sonnet 5.5 and Opus 5.5, 0.1x as the standard rate
    write_multipliers: {"5m": 1.25, "1h": 2.0}   # keyed by TTL
    min_cacheable_tokens: 512
    max_breakpoints: 4
  quality_prior: {}                    # per task, e.g. {code: 0.8}; missing tasks use the global prior (§7.5)
  latency_prior: {ttft_ms_p50: null, output_tps_p50: null}   # used until the latency predictor has data (§10.5)
  output_tokens_prior: {}              # per-task median output tokens, the length model's cold start (§8.5)
  beta_headers: []                     # Anthropic beta headers this model needs (§6.6)
  data_policy: null                    # the human's note from the provider's terms (§16.3)
  unmeasured: false                    # true while no run of ours has called it (§18.3)
```

- Claude Code fills prices, cache rules and capabilities from official pages while building M4, and records the URL and date for each entry. These are public pages, so this needs no keys.
- `capabilities.prompt_cache` is never written by hand: the loader derives it from `cache.mode`, so the two cannot disagree.
- Cache rules differ by provider and even by model generation. Anthropic charges 1.25× for 5-minute writes and 2× for 1-hour writes, with reads at 0.1× of the input price, or less on some models ([docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)). OpenAI's models from GPT-5.6 on charge a cache-write premium and accept explicit cache breakpoints, while earlier ones cache implicitly with no write premium ([docs](https://developers.openai.com/api/docs/guides/prompt-caching)). The catalog therefore stores rules per model, never per provider.
- Local models use `local/<name>` IDs and have no API price: their decision and accounting costs come from §8.4 and §8.7. Their tokenizer is `hf`, pinned to the served revision, and their context window is the `max_model_len` chosen at launch (§10.3), set as a config override (§18.1).
- The two fake models (§10.7) have entries too, marked `source: synthetic`, with made-up prices so cost logic can be tested offline: `fake/small` is free and `fake/large` costs 3 and 15 USD per million input and output tokens. Validation rejects `source: synthetic` on any other model.
- Every catalog change is versioned and audited, and every ledger row stores the catalog version it was priced with.
- A price that a provider announces for a later day stands in `price_from` under that day, counted in UTC, and the loader puts the one in force into `price`. The day a price changes, the same file gets another version, which restarts a running gateway as an edit to the catalog does (§12.10, ADR 0047).
- `switchyard catalog check` compares the entries with each hosted provider's own list of models, which is a free call, and reports the models that are new, the ones that the list no longer names and the entries read more than 30 days ago (ADR 0048).

### 8.3 API request cost

Input tokens split into those read from cache (T\_read), written to cache (T\_write) and neither (T\_unc). With input price p\_in, output price p\_out, read multiplier r\_read and write multiplier r\_write for the chosen TTL:

```latex
\hat c_{api}(x,m) = p_{in}\left(T_{unc} + r_{read}\,\hat T_{read} + r_{write}\,T_{write}\right) + p_{out}\,\mathbb{E}\left[T_{out}\mid x,m\right]
```

- T\_read is the expected cached prefix for this model (§7.8).
- T\_write follows from the cache plan (§9.4): tokens up to the last breakpoint that are not already cached. It is 0 for automatic caches with no write premium.
- E\[T\_out\] includes reasoning tokens and comes from the length model (§8.5).
- The price tier is chosen by total input tokens.
- Accounting cost uses the same formula with real usage (§6.4).

### 8.4 Local GPU cost

The GPU-seconds a request consumes, using throughput curves measured in M11 (§10.5):

```latex
g(x,m) = \frac{T_{unc}}{\Theta_{prefill}(m)} + \frac{\mathbb{E}[T_{out}]}{\Theta_{decode}(m,B)}
```

Here Θ\_prefill is prefill throughput in tokens per second, and Θ\_decode(m, B) is aggregate decode throughput at the current batch size B, so each request is charged its share of a shared batch. Prefix-cache hits cost almost no prefill.

Decision cost depends on how the GPU is paid for:

| Mode | Decision cost | Why |
| --- | --- | --- |
| `owned` | g × (P\_active − P\_idle) / 3.6e6 × price per kWh + π(t) × g | Only the extra energy is marginal |
| `rented_hourly`, instance running | π(t) × g | Rent and energy are already sunk for the hour |
| `serverless`, billed per second | Wall-clock seconds × price per second, plus a cold-start penalty when scaled to zero | Behaves like an API with a per-second price |

π(t) is a congestion price in USD per GPU-second. It charges a request for the delay it imposes on others:

```latex
\pi(t) = \pi_0\,\frac{\rho_t}{1-\rho_t},\qquad \rho_t = \min\!\left(0.99,\;\max\!\left(u^{kv}_t,\; \frac{n^{run}_t + n^{wait}_t}{N_{max}}\right)\right)
```

where u\_kv is KV-cache usage, n\_run and n\_wait are running and waiting requests from vLLM metrics, and N\_max is `max_num_seqs`. π₀ defaults to 0 (off). Experiment E8 measures what turning it on does to interactive tail latency under mixed load.

### 8.5 Output-length model

- Predicts the mean and 95th percentile of output tokens per (model, request) with quantile gradient boosting (scikit-learn `HistGradientBoostingRegressor`, quantile loss).
- Features: task, prompt family, input tokens, `max_output_tokens`, schema flag and reasoning flag. Reasoning models get a separate reasoning-token model.
- Cold start uses the catalog's per-task `output_tokens_prior`. Predictions are clamped to `max_output_tokens`. Quality is measured by pinball loss and stored with the router artifact.
- Estimates use the mean. Reservations never use predictions; they use the worst case (§11.2).

### 8.6 Budget pacing

Spending a budget B well over a period is a constrained problem: maximize total quality subject to total cost at most B. Its Lagrangian relaxation routes each request by maximizing q − λc, which is exactly the utility policy, so pacing reduces to choosing λ. Every 60 seconds, per app:

```latex
e_t = \frac{S_t - B\,F(t)}{B},\qquad \lambda_{t+1} = \mathrm{clip}\left(\lambda_t\,e^{\eta\,e_t},\; \lambda_{min},\; \lambda_{max}\right)
```

S\_t is spend so far in the period, F(t) is the expected cumulative share of the period's traffic (an hour-of-week curve learned from the ledger, linear until there is history), and η = 0.5 by default. Overspending raises λ and pushes traffic to cheaper models; underspending lowers it.

- At the soft limit (default 80% of B), λ gets an extra multiplier and the human is notified.
- At the hard limit, paid models become infeasible (`budget_exhausted`) and only local models remain, or approvals apply (§11.3).
- The simulator (M13) tests that pacing tracks its target within ±10% after one simulated day, without oscillating.

### 8.7 Accounting, reconciliation and break-even

- Each attempt records: estimated decision cost, actual cash cost, allocated GPU cost, measured energy when available, and cache savings (the uncached price minus the actual price).
- Allocation: each period's fixed GPU cost F (rent, or purchase price over expected lifetime hours plus energy) is spread over requests by GPU-seconds share. Idle time is reported separately as idle cost, never hidden inside per-request numbers. The function that spreads it is written, but the daily job that would run it and fill `gpu_alloc_nusd` on attempts and requests from their `gpu_seconds` is not built, so that column stays empty.
- Reconciliation is not built (M39). It would be a daily job that compares our API cost totals with what the provider reports, with drift under 2% as its target. OpenRouter alone returns a cost with each call, and no model of our catalog goes through it, while the usage APIs of the other providers need admin keys. Until then a cost is only as right as the catalog's prices.
- Break-even (E9) compares one open model served locally with the same model on a hosted API, so model quality is held fixed. With g the GPU-seconds per request for the workload mix, F\_h the fixed cost per hour, utilization u and hosted cost per request c\_api (cache discounts included):

```latex
c_{local}(u) = \frac{F_h\,g}{3600\,u},\qquad u^{*} = \frac{F_h\,g}{3600\,c_{api}},\qquad N^{*}_{month} = \frac{3600\,u^{*}\,H}{g}
```

where H is the hours per month the GPU is on. Local is cheaper above u\*, and N\* is the monthly request volume at break-even. The 2026 cloud-versus-on-premise case study found prompt caching can flip this comparison at low utilization, so c\_api MUST include measured cache hit rates ([arXiv:2607.13080](https://arxiv.org/abs/2607.13080)).

## 9. Context and memory management

Switchyard manages memory at three levels: tokens in the prompt (counting, fitting, compacting), caches across requests (provider prompt caches, sessions, response caches), and bytes on the GPU (KV cache and weights).

### 9.1 Token counting

| Backend | Method | Exactness |
| --- | --- | --- |
| vLLM and other local Hugging Face models | Fast tokenizer plus the model's chat template (`apply_chat_template` with tools), pinned to the served weights' revision | Exact; tests compare with vLLM `/tokenize` |
| llama.cpp, Ollama | The source model's tokenizer when the GGUF came from a known repo, else the heuristic | Near exact |
| OpenAI | tiktoken with the model's encoding, plus per-message and tool-schema overhead | Estimate, calibrated |
| Anthropic | Per-content-type characters-per-token heuristic, calibrated. The count-tokens endpoint is called only when an estimate is within 10% of a window limit, and the result is cached | Estimate, calibrated |
| Others | Heuristic | Estimate, calibrated |

- **Calibration.** For each model, an EWMA (α = 0.05) of observed over estimated input tokens corrects later estimates. Its error is exported as `switchyard_token_estimate_error_ratio` (§13.2).
- **Safety margin.** Window checks use estimate × 1.02 + 64 tokens.
- **Incremental counting.** Counts are cached per (tokenizer, message hash), so a growing conversation tokenizes only its new messages. Each message is counted with its chat-template wrapper. If a template breaks additivity by more than 0.5% on the test fixtures, near a window limit the whole prompt is counted at once instead.

### 9.2 Context fitting

Fitting runs for a candidate only when input plus output reserve exceeds its window and the app allows transforms. The output reserve is the output limit the gateway sends upstream, which is the client's `max_output_tokens` or, when that is unset, the app's default, and a request pinned to a model is checked against its window the same way, so a routed request and its pinned twin are fitted or refused alike (ADR 0037). Steps run in order and stop as soon as the prompt fits:

1. **Trim old tool results.** Results older than the last `keep_recent_turns` (default 2) turns keep their first 256 and last 256 tokens, joined by `[... N tokens removed by switchyard ...]`.
2. **Drop old reasoning parts**, except those the target needs for continuity.
3. **Compact** the oldest unpinned span into checkpoint summaries (§9.3).
4. **Drop whole old turns** after the pinned messages, never separating a tool call from its result.
5. If it still does not fit, the candidate is infeasible (`context_overflow`).

Pinned by default: the system prompt, the first user message (usually the task statement) and the last `keep_recent_turns` turns. Invariants, all property-tested (§20.5):

- The system prompt and the last user message or tool result are byte-identical.
- Every tool result has its call, and every call has its result except in the final assistant turn.
- Message order is preserved.
- The final count is at most the window minus the margin.
- Every transform is recorded with its type, span and tokens removed.

A transformed request carries the feature `transformed=true`, with a default quality penalty of −0.05 in q until enough labels exist to learn the real effect.

### 9.3 Compaction checkpoints

Summaries are made append-only, so fitting a small window does not destroy prompt caching.

- For apps with `allow_context_transform: true`, compaction starts when uncompacted history passes `compact_at` (default 60% of the smallest candidate window). It summarizes the oldest span in chunks of `chunk_tokens` (default 8,192) cut at message boundaries.
- A checkpoint never changes once made. Later prompts are \[system\]\[summary 1\]…\[summary k\]\[recent raw turns\], so the prefix up to the last summary is identical from turn to turn and stays cached. A prompt uses checkpoints only when its candidate needs fitting (§9.2, step 3); a candidate whose window holds the raw history gets it unchanged.
- The `compactor` model (a local small model by default) uses a versioned prompt that must keep facts, numbers, entities, decisions, open tasks and the key values of tool results, in at most `summary_tokens` (default 512) per chunk.
- Summaries are stored in the `compactions` table, keyed by (session, span hash, compactor model and prompt version).
- When a session's growth predicts it will cross the threshold within two turns, compaction runs in the background ahead of time, so the user-facing request does not wait for it.
- E6 measures the quality cost of compaction against full context on a large-window model.

### 9.4 Prompt-cache plans

The adapter turns a cache plan into provider fields.

- **Anthropic.** If the client set `cache_control`, respect it. Otherwise, when the prompt is above the model's minimum cacheable length, use automatic caching (top-level `cache_control`) or explicit breakpoints after tools plus system and after the last checkpoint summary, within the four-breakpoint limit. Writing a cache entry is worth it only when the expected number of reuses within the TTL, n̂, satisfies:

```latex
\hat n\,(1 - r_{read}) > r_{write} - 1
```

With Anthropic's multipliers that means n̂ > 0.28 for a 5-minute write and n̂ > 1.11 for a 1-hour write at the standard read rate. n̂ comes from the session's request rate.

- **OpenAI.** Set `prompt_cache_key` to a hash of (app, session), or of (app, prompt family) for stateless calls. OpenAI suggests about 15 requests per minute per key, so busy families spread over k keys by appending `request_seq mod k`. Retention and explicit-write fields follow the catalog entry for that model generation. For GPT-5.6 and later the key no longer affects hit rates, so it is sent without partitioning, for cache accounting only.
- **vLLM.** Automatic prefix caching does the work; prefix-aware replica scoring (§10.6) raises hit rates.
- **Stable serialization.** Tool schemas and any JSON that Switchyard writes into prompts are serialized with sorted keys and fixed separators. Anthropic's docs warn that non-deterministic key order breaks caching.

### 9.5 Session state

- **Session ID**, in order: the explicit `session_id`, then the client's `prompt_cache_key`, then a derived hash of (app, key, system-prompt hash, first-user-message hash). Derived sessions expire after 30 minutes idle and explicit ones after 24 hours, both configurable.
- **State**, kept in an in-memory LRU of 10,000 sessions with write-behind to the `sessions` table every `storage.state_flush_s` seconds (default 5) and at shutdown, read back at startup:
  - app, created and last-seen times, turn count;
  - per model: last sent time, rolling prefix hashes at message boundaries, prefix tokens and estimated cached tokens;
  - current model and provider family, and the tool-ID map (§6.3);
  - the role of each prompt that it sent, for its last 20 prompts (§7.2);
  - checkpoint IDs, cumulative cost, lease ID and the loop-guard window (§12.8).
- **Prefix match.** The rolling SHA-256 over canonically serialized messages gives the longest common prefix with what was last sent to each model, and so its prefix tokens.

### 9.6 Response caches

**Exact cache**

- The key is SHA-256 over (app, requested model, policy version, canonical messages, tools and generation parameters).
- A request is eligible when temperature is 0 or a seed is set, and the app has not disabled caching.
- Entries live 24 hours by default, in memory with an LRU size cap, and are written behind to the `cache_entries` table only for apps that store full content (§16.3), so a restart keeps them.

**Semantic cache** (opt-in per app)

- Only `user_turn` requests without tools, scoped by (app, prompt family, parameter hash), and only when any earlier context is identical.
- A hit needs cosine similarity of at least `cache.semantic.threshold` (default 0.97, tuned in E10) and all of these guards:
  - the sets of numbers, dates, tickers and capitalized entities, URLs and quoted strings are equal;
  - negation words match;
  - the length ratio is between 0.8 and 1.25;
  - the entry is younger than its TTL (default 6 hours).
- Hits return `x-switchyard-cache: semantic`, and the trace names the matched request and its similarity. Two queries such as the price of one ticker today and the price of another embed almost identically; the guards exist for exactly that case.

### 9.7 GPU memory planning

`switchyard fleet plan --gpu-mem 24GiB --model <hf-id>@<revision> [--kv-dtype fp8] [--max-model-len 32768]` fetches only `config.json` and the safetensors index from the Hub, never the weights, and computes:

- **Weights** W: the sum of tensor sizes in the safetensors index.
- **KV bytes per token**, with L layers, H\_kv KV heads, head size d\_head and s\_kv bytes per element (2 for BF16, 1 for FP8):

```latex
b_{kv} = 2\, L\, H_{kv}\, d_{head}\, s_{kv}
```

Sliding-window and hybrid layers hold less than the whole context. The planner reads them from `config.json`; check the fields per model family.

- **KV memory** M\_kv = U × M\_gpu − W − A, where U is `gpu_memory_utilization` (default 0.90) and A is the activation and CUDA-graph reserve (default 1.5 GiB + 2% of GPU memory, calibrated from vLLM startup logs).
- **Capacity**: N\_kv = M\_kv / b\_kv tokens, and N\_kv / `max_model_len` sequences at full context.
- **Recommendations** for `max_model_len`, `max_num_seqs` and KV dtype, whether two models fit side by side, and the LoRA overhead.

Worked example with illustrative numbers, not a specific model: L = 48, H\_kv = 8, d\_head = 128 in BF16 gives 2 × 48 × 8 × 128 × 2 = 196,608 bytes (192 KiB) per token. 10 GiB of KV memory then holds about 54,600 tokens, or 6 full sequences at 8K context. FP8 KV doubles both.

After vLLM starts, the planner compares its prediction with the KV-cache size vLLM logs and records the error in `docs/results/vram_planner.md`. The target is 10% or less.

## 10. Local inference fleet

Local models run on vLLM (llama.cpp for CPU and Mac development) under configs chosen by measurement, and Switchyard watches their queues closely enough to predict latency and spill traffic to APIs before a latency target breaks.

### 10.1 Backend types

| Type | Adapter profile | Queue metrics | Use |
| --- | --- | --- | --- |
| `vllm` | `openai_compat` / `vllm` | `/metrics` with vLLM names | Primary local serving |
| `llamacpp` | `openai_compat` / `llamacpp` | `/metrics` with `--metrics` | CPU and Apple-silicon development |
| `ollama` | `openai_compat` / `ollama` | none | Convenience only |
| `fake` | `fake` | Synthetic, vLLM-named | Tests and simulations (§10.7) |

Each backend in config has an ID, type, base URL, the catalog models it serves, GPU IDs, a payment mode with its cost parameters (`owned`, `rented_hourly`, `serverless`; §8.4), an admission cap (§12.5) and an optional residency group (§10.8).

### 10.2 Hardware profiles and candidate models

Models fill three roles: `local-small` (classify, extract, compact, verify), `local-medium` (general work and agent steps) and `local-large` (hard reasoning, 80 GB GPUs only). The candidate pool as of November 2026, to be re-checked in M10:

- [Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/): E2B and E4B edge models, a 26B mixture-of-experts with 3.8B active parameters, and a 31B dense model. Apache 2.0, released April 2, 2026, with native function calling.
- [Qwen3.8-27B](https://www.lindy.ai/blog/qwen-3-8): dense, Apache 2.0, released August 14, 2026. About 56 GB of BF16 weights, or about 18 GB at 4 bits.
- gpt-oss-20b and gpt-oss-120b (Apache 2.0, 2025). vLLM's tool parser for them is `openai` ([vLLM tool calling](https://docs.vllm.ai/en/latest/features/tool_calling/)).
- Older, well-tested fallbacks: Qwen3-4B-Instruct-2507 and Qwen3-30B-A3B-Instruct-2507 (Apache 2.0).

| Profile | Hardware | `local-small` | `local-medium` | `local-large` | Notes |
| --- | --- | --- | --- | --- | --- |
| `cpu-dev` | Any machine, no GPU | Gemma 4 E2B (GGUF, llama.cpp) | none | none | Functional tests only, never performance claims |
| `apple-silicon` | M-series Mac, 32 GB or more | Gemma 4 E4B (llama.cpp, Metal) | Gemma 4 26B MoE at 4 bits | none | Results kept in their own table |
| `gpu-24g` | RTX 3090 or 4090, L4, A10G | Gemma 4 E4B | gpt-oss-20b, or Qwen3.8-27B at 4 bits | none | One medium model, or small and medium split by the planner |
| `gpu-48g` | L40S, RTX 6000 Ada, A6000 | Gemma 4 E4B | Qwen3.8-27B or Gemma 4 26B MoE in FP8 | none |  |
| `gpu-80g` | A100 or H100, 80 GB | Gemma 4 E4B | Qwen3.8-27B in BF16 | gpt-oss-120b | Swap or split, per the planner |

Selection procedure for each role in M10:

1. List candidates that the pinned vLLM version serves with tool calling, that are ungated under Apache 2.0 or MIT, and that the VRAM planner (§9.7) fits with at least 16K context at concurrency 8.
2. Run the smoke eval suite (§14.1) and a short serving benchmark on each.
3. Pick the best quality per GPU-second. Record the choice, revisions and numbers in an ADR.

### 10.3 vLLM launch configuration

Launch profiles live in `deploy/vllm/<profile>.yaml` and are rendered into a `vllm serve` command. Fields: `model`, `revision`, `served_model_name`, `port`, `gpu_memory_utilization`, `max_model_len`, `max_num_seqs`, `max_num_batched_tokens`, `kv_cache_dtype`, `quantization`, `enable_prefix_caching`, `enable_auto_tool_choice`, `tool_call_parser`, `reasoning_parser`, `structured_outputs_backend`, `speculative_config`, `enable_sleep_mode`, `enable_lora`, `max_lora_rank`, `max_loras`, `lora_modules` and `extra_args`. A GPU profile may also hold a `specialist` block, outside its servers, which names the base of M17's specialist, its family of prompts, its adapter and how vLLM serves the base, and which only `switchyard bench specialist` and the role 'specialist' of `switchyard fleet up` start, with the trained adapter beside the base (M29, ADR 0039). A file in `deploy/forms/` has the same shape, with one server for each form of one model, which E3 starts one after another (ADR 0042). A rendered example:

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve openai/gpt-oss-20b --revision <commit-sha> \
  --served-model-name gpt-oss-20b --host 127.0.0.1 --port 8001 \
  --gpu-memory-utilization 0.90 --max-model-len 32768 --max-num-seqs 64 \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser openai \
  --enable-sleep-mode --api-key "$VLLM_API_KEY"
```

- The renderer checks every flag against `vllm serve --help` of the installed version and fails on unknown flags. Flags get renamed between releases (structured outputs, for example, moved under `--structured-outputs-config.backend`).
- `VLLM_SERVER_DEV_MODE=1` exposes the sleep endpoints, so it is allowed only on servers bound to loopback.
- `switchyard fleet up <profile>` starts vLLM as a subprocess, or prints the command with `--print`. It logs to `var/logs/vllm-<id>.log`, waits for `/health` (up to 600 s for large models) and registers the backend. `fleet down` sends SIGTERM, waits 30 s, then SIGKILL.
- `deploy/compose.yaml` offers the same with the official `vllm/vllm-openai` image pinned to a tag.
- Every benchmark saves the rendered command, the vLLM version, the model revision and `nvidia-smi` output (§15.2).

### 10.4 Health and metrics scraping

Every second, each vLLM backend's `/metrics` is scraped for `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`, `vllm:prefix_cache_queries`, `vllm:prefix_cache_hits`, `vllm:num_preemptions` and `vllm:engine_sleep_state`. The histograms `vllm:time_to_first_token_seconds`, `vllm:request_queue_time_seconds` and `vllm:inter_token_latency_seconds` are read for drift checks. Names follow the [vLLM metrics docs](https://docs.vllm.ai/en/latest/usage/metrics/) as of November 2026 and live in one mapping table, so a rename is a one-line fix.

- The prefix-cache hit rate is Δhits / Δqueries over 60 s.
- The gateway's own per-backend in-flight counters are fresher than the 1 s scrape and are used alongside it.
- Three failed scrapes in a row mark the backend `degraded`; routing then uses gateway counters only. Three failed `/health` probes open its circuit breaker (§12.3).

### 10.5 Latency predictor

For each local (backend, model), fitted from the M11 sweeps and corrected from live traffic:

- TTFT = queue wait + prefill, where prefill = a + T\_unc / Θ\_prefill(B) and queue wait ≈ (queued prefill tokens) / Θ\_prefill + n\_wait × ε, where ε is the per-request scheduling overhead fitted from the same sweeps.
- Per-token decode time TPOT(B) is a piecewise-linear fit in batch size B, and end-to-end = TTFT + T\_out × TPOT(B + 1).
- Tables are interpolated over (batch size, prompt-length bucket) from benchmark JSON. A live EWMA of residuals corrects bias.
- Latency is modeled as log-normal with σ fitted from residuals, which gives p50, p90 and the closed-form expected SLO overshoot used in §7.6.
- For APIs, per (provider, model), TTFT and TPOT are the start and the slope of a straight line through the last 50 finished calls in the ledger, fitted again after every tenth new one, with the catalog's `latency_prior` until there are 20 of them. The prompt's length does not count, and neither does the hour of the day (ADR 0052).
- An asleep model adds its measured wake time to TTFT (§10.8).

### 10.6 Replica scoring

When several backends serve the same model, for example two GPUs, each is scored as w\_prefix × expected prefix-hit tokens − w\_load × predicted queue delay, with ties going to the least loaded. Expected prefix hits come from a per-backend index of recent prompts' 16-token block hashes (local prompts are tokenized exactly anyway), held in an LRU of 50,000 blocks, aged by KV-cache pressure. This is a single-host version of llm-d's prefix-cache scorer. With one backend per model it does nothing, but it is tested with two fake backends.

### 10.7 Fake backends

Fakes make every layer testable offline and give tests a ground truth to check learning against.

- **Fake provider**, in-process for unit tests, and **fake server** via `switchyard fake-backend --profile <file> --port 8001`. The server speaks the OpenAI-compatible API, and exposes `/metrics` with vLLM metric names, `/health`, `/tokenize`, and `/sleep`, `/wake_up` and `/is_sleeping`.
- **Profiles** in `tests/fixtures/fake_profiles/*.yaml`:

```yaml
models:
  fake/small:
    skills: {extract: 0.92, classify: 0.90, chat: 0.70, reason: 0.35, code: 0.30, default: 0.50}
    verbosity: {mean_tokens: 120, sd_tokens: 40}
    json_error_rate: 0.03
    latency: {ttft_ms_base: 40, prefill_tps: 20000, tpot_ms: 8, jitter_sigma: 0.2}
    capacity: {max_num_seqs: 32, decode_slowdown_per_seq: 0.03}
    failures: {error_rate: 0.0, rate_limit_rate: 0.0, timeout_rate: 0.0, midstream_drop_rate: 0.0}
    sleep: {wake_ms: 1500}
  fake/large:                            # unset fields take the schema defaults
    skills: {extract: 0.97, classify: 0.95, chat: 0.90, reason: 0.92, code: 0.90, default: 0.90}
    judge: {accuracy: 0.90, first_position_bias: 0.05}
time_scale: 1.0
```

- **Two fake providers.** Configs and tests bind `fake/small` to provider `fake-local`, which plays a local GPU backend (payment mode `owned`, synthetic vLLM metrics, sleep and wake), and `fake/large` to `fake-api`, which plays a paid API (rate limits with `Retry-After`, no metrics). Both read the same profile file. Capabilities and prices come from the catalog (§8.2), as they do for real models, so the local and API cost paths both run offline.
- **Judge mode.** Asked to judge (§14.5), a fake returns the gold verdict with probability `judge.accuracy` (default 0.75) and the opposite verdict otherwise, and `first_position_bias` makes it favor whichever answer comes first. Position swapping and κ calibration are tested against this known truth.
- **Answers with planted skill.** The eval runner passes the item ID, task and gold answer to fake models in request `metadata` (`eval_item_id`, `eval_task`, `eval_gold`); adapters drop these keys for every real provider, and the gateway accepts them only from the `eval` app. For an item with a gold answer, the fake returns it when hash(seed, model, item ID) < skill\[task\], and otherwise a plausible wrong answer: a perturbed gold value or a distractor. JSON tasks return schema-valid JSON, except at `json_error_rate`. Tool tasks pick the right tool with the same probability. In AgentLoop, `eval_gold` carries the oracle's next tool call, so a fake takes each step correctly with probability skill\[`tool_step`\] (or `default`), and success rates are known in advance. Items without gold get templated text.
- **Load behavior.** A queue with `max_num_seqs` slots approximates continuous batching: TTFT is queue wait plus base plus prompt tokens over `prefill_tps`, and each token takes `tpot_ms` × (1 + `decode_slowdown_per_seq` × (running − 1)). Streams emit at that pace, scaled by `time_scale` so tests run fast.
- **Metrics** are computed from the queue state, including a simulated prefix cache built on an LRU of prefix hashes.
- **Planted-structure test.** A router trained on fake matrix data MUST learn the skill table: `fake/small` for `extract`, `fake/large` for `reason`, with APGR above 0.8 (§20.3).
- The [llm-d inference simulator](https://llm-d.ai/docs/architecture/Components/inference-sim) MAY be used as an independent check that the scraper reads vLLM-shaped metrics correctly.

### 10.8 Model residency

On one GPU, the residency manager keeps one model awake and others asleep using vLLM sleep mode ([docs](https://docs.vllm.ai/en/latest/features/sleep_mode/)). Level 1 moves weights to CPU RAM and drops the KV cache, needs `--enable-sleep-mode` and `VLLM_SERVER_DEV_MODE=1`, and is driven by `POST /sleep?level=1`, `POST /wake_up` and `GET /is_sleeping`.

- **Demand.** Each model tracks an EWMA of requests for which it was the preferred choice, including lost demand: requests that went elsewhere only because it was asleep.
- **Switch rule.** Wake a model when its expected utility gain over the next 10 minutes exceeds the switch cost: wake time, lost throughput and the active sessions' KV prefixes. Hysteresis prevents thrashing. The awake model drains first, waiting at most 30 s.
- **Host RAM.** Sleeping weights must fit host RAM with headroom. Otherwise level 2 is used, which discards weights and reloads them, so wake time is longer and is modeled that way.
- **Measured, not assumed.** Sleep and wake times per model are measured in M11 and feed the latency predictor.
- Residency is off by default and can be overridden through the admin API.

### 10.9 Capacity control for rented GPUs

Capacity control is off by default, because starting a rented GPU spends money.

- `manual` mode (the default): Switchyard only observes whether the backend is up, routes around it when it is down, and reports idle cost.
- `script` mode: the human supplies `deploy/capacity/start.sh` and `stop.sh` for an instance they already rent (H3) and sets `capacity.enabled: true`. Claude Code never writes scripts that create accounts or new resources.
- Rule: keep the instance on while the expected API spend it saves per hour exceeds its hourly price plus a margin; stop it after `idle_minutes` (default 20) below that; account for cold-start time when deciding to start.

## 11. Governance

Governance makes spending safe to delegate: budgets cannot be overspent even under concurrency, expensive or unusual calls wait for a human, agent runs get one approved envelope instead of hundreds of prompts, and every change to routing is gated and recorded.

### 11.1 Budgets

- **Scopes:** `global`, `app:<name>`, `key:<id>` and `lease:<id>`. A request must fit every budget in its scope at once.
- **Fields:** ID, scope, period (`day`, `week`, `month` or `lease`), `limit_usd`, `soft_limit_pct` (default 80), `on_soft` (`notify` or `raise_lambda`), `on_hard` (`local_only` by default, `require_approval` or `block`), `count_local`, `count_synthetic`, and `timezone` for period boundaries (default `America/Los_Angeles`).
- **What counts:** cash cost of API calls. Local GPU cost counts only when `count_local: true`, because owned and rented-hour GPU cost is already sunk (§8.1). The synthetic costs of fake models count only when `count_synthetic: true`, which budget tests and the simulator set, so local runs on fakes never use up a real budget.
- Changes through the admin API or CLI are audited (§11.7).

### 11.2 Reservations

Every call reserves its worst-case cost before dispatch and settles to its real cost afterwards, so concurrent requests can never jointly overspend.

- **Worst case:** input at full price with no cache hits, plus any planned cache-write premium, plus output at the effective maximum, which is the smallest of the client's limit, the app's cap and the model's limit. Estimated (not exact) token counts get a 10% margin.
- **Bounded output.** If the client set no output limit, Switchyard sends the app's `default_max_output_tokens` (default 4,096) upstream, or `default_max_output_tokens_reasoning` (default 32,768) when reasoning is on, so the worst case is real. Lowering a client's limit is recorded as the transform `max_tokens_capped`.
- **Atomicity.** Each budget has an asyncio lock. A reservation takes the locks of every budget in scope in sorted ID order (no deadlocks), checks all, reserves on all, and appends `reserve` events to `budget_events` in one synchronous SQLite transaction on a dedicated connection, all before the locks are released and before dispatch (ADR 0005).
- **Settlement** replaces the reservation with the real cost and releases the rest. Real cost above the reservation, possible only through token-estimate error, is logged as an `overrun` event and alerts.
- **Cascades** reserve one step at a time. If an escalation cannot reserve, the best answer so far is returned with `x-switchyard-degraded: budget_cascade_cut`.
- **Crash recovery.** On startup, reservations without a settlement are settled at their reserved amount. That may over-count, but it never under-counts.
- Property test (§20.5): 200 concurrent fake requests against a budget that fits 50 settle to a total at or below the limit, every time.

### 11.3 Approvals

Rules are YAML, evaluated after the routing decision:

```yaml
approvals:
  default_mode: fail_fast          # fail_fast | hold | degrade
  hold_max_s: 120
  expiry_s: 3600
  include_preview: false           # prompt preview in notifications; public sensitivity only, 200 characters
  rules:                           # a budget with on_hard: require_approval adds its own rule (§11.1)
    - name: expensive-request
      when: {estimated_cost_usd_gt: 0.50}
      action: require_approval
    - name: opus-for-trading
      when: {app: trading, model_glob: "anthropic/claude-opus-*"}
      action: require_approval
    - name: big-lease
      when: {lease_max_usd_gt: 5.00}
      action: require_approval
  notify:                          # an empty webhook_url turns notifications off
    webhook_url: "${env:SWITCHYARD_APPROVAL_WEBHOOK:-}"
    format: ntfy                   # ntfy | slack | generic
    hmac_secret: "${env:SWITCHYARD_WEBHOOK_SECRET:-}"
```

- **States:** `pending` goes to `approved`, `denied`, `expired` or `cancelled`. An approved one-off approval becomes `consumed` when its request runs.
- **Record:** ID, created time, rule, app, key, a request summary (model, task, estimated cost, token counts), scope (`request`, `lease`, `standing` or `promotion`), expiry, decider, decision time, note and the consuming request.
- **Modes:**
  - `fail_fast`: return 403 `approval_required` with the approval ID. The client re-sends with `approval_id`, which is accepted only for the same key and app, an unchanged request fingerprint, and before expiry.
  - `hold`: keep the request open until a decision, for at most `hold_max_s`, or for a shorter `approval_wait_s` when the client sets one above 0; then proceed if approved, or return 403 `approval_required` with the approval ID so the client can retry. In `fail_fast` mode, a client's `approval_wait_s` above 0 turns on the same hold for that request.
  - `degrade`: route to the best candidate that triggers no rule, and set `x-switchyard-degraded: approval_avoided`.
- **Standing approvals.** Approving with a scope (app, model glob, cap per request, total cap, end date) creates a standing rule that later matching requests pass while the caps last.
- **Deciding:** `switchyard approvals approve <id>` or `deny <id>` in the CLI, or the inbox page (§13.6). Notifications are signed with HMAC-SHA256 in `x-switchyard-signature` and never contain a link that approves without authentication.

### 11.4 Leases

A lease gives an agent run one budget envelope behind a single approval.

- `POST /v1/leases` with `{app, max_usd, ttl_s, max_requests, purpose, allowed_models}` returns `active`, or `pending_approval` when a rule such as `big-lease` fires. TTL is at most 24 hours.
- Requests that carry the lease ID add it as a budget in scope (§11.1).
- When the lease cannot cover the next reservation, its `on_exhausted` setting applies: `local_only` (the default), `require_approval` or `error` (402 `lease_exhausted`). To go further, the agent opens a new lease.
- Closing a lease releases what is unspent and stores a run summary: spend, requests, models used, cache savings and escalations. For example: “$0.42 across 187 calls, 71% local”.
- With `inherit_lease_in_session: true`, requests in the same session that omit the lease ID inherit it.

### 11.5 Versioning

- A policy version is the first 7 hex characters of SHA-256 over its canonical JSON config. A router artifact version is `name@vN` plus the SHA-256 of its manifest.
- The `policies` table stores name, version, stage (`draft`, `shadow`, `canary`, `live`, `retired`), creation time and author, config JSON, router artifact, eval report hash, and the approver with time.
- Each policy name has exactly one `live` version, at most one `canary`, and any number in `shadow`. Every decision records the versions it used (§7.10).

### 11.6 Promotion lifecycle

A new policy or router reaches live traffic only through these stages, and can be rolled back at any time.

1. **Preview.** `switchyard policy preview <name>@<version> --since 7d` replays logged decisions with the candidate (§14.8), each as the first request of a session of its own, so the live sessions neither steer the replay nor change through it. The report gives the share of decisions changed and the change in estimated cost, predicted quality (and measured quality where eval labels exist) and latency, by app and task, with the 20 most-changed examples (content only where storage allows).
2. **Offline gate.** On the held-out eval matrix, the quality drop's upper 95% bound is at most 1 point, cost does not rise, and expected calibration error is at most 0.05 (§14.9).
3. **Shadow.** For at least 500 live requests or 3 days, the candidate decides alongside the live policy without executing. Agreement and projected cost are logged. An optional daily shadow-execution budget runs disagreements to measure quality with verifiers and the judge.
4. **Canary.** A share of traffic (default 10%), assigned by hash of session or request ID, uses the candidate. A sequential non-inferiority test watches verifier pass rate, feedback reject rate, latency and cost per request. A guardrail breach, such as reject rate up 3 points at 95% confidence, rolls back automatically.
5. **Promote.** `switchyard policy promote <name>@<version>` requires every gate report, stored with its hash. With `lifecycle.promotion: auto` (the default), the nightly job promotes a candidate as soon as every gate passes; with `manual`, promotion also needs a human approval of scope `promotion` (H7). The first router has no live traffic to shadow or canary, so it is promoted on the offline gates alone, which it must pass against every baseline in §14.7; later versions go through every stage. It is written to the audit log.
6. **Rollback.** `switchyard policy rollback <name>` swaps back to the previous live version at once, also audited.

### 11.7 Audit log

- The `audit_log` table is append-only: sequence number, time, actor (a key ID, `human:cli` or `system`), action, object, details JSON, previous hash and hash.
- hash = SHA-256(previous hash ‖ canonical JSON of the row without its hash).
- Audited actions: approval decisions, budget changes, key creation and revocation, policy stage changes, catalog changes, config reloads, capacity start and stop, cache flushes and residency changes.
- `switchyard audit verify` recomputes the chain and reports the first broken sequence number.
- Every day the head hash is written to `var/audit_anchor.txt` and into the daily summary, so tampering with the database is detectable against an outside copy. The log is tamper-evident, not tamper-proof.

## 12. Reliability and performance

Every request runs under one deadline, failures are classified once (§6.5) and handled by retry, fallback or circuit breaker, nothing is retried after bytes reach the client, and the gateway's own overhead has a measured budget.

### 12.1 Timeouts

| Timeout | Local default | API default | Meaning |
| --- | --- | --- | --- |
| connect | 2 s | 5 s | TCP and TLS connect |
| ttft | 30 s | 60 s, or 300 s for reasoning models | Time to the first token |
| idle | 30 s | 60 s | Longest gap between stream chunks |
| attempt | 600 s | 600 s | One upstream attempt |
| request deadline | 3 × the latency target, at most 600 s; for a stream it bounds the first token, after which the idle and attempt timeouts apply | same | The whole request, including retries and cascade steps |

Requests pinned to a model, and requests with reasoning on, take the 600 s attempt limit as their deadline unless the request sets `latency_slo_ms` itself, because a drop-in client expects the model it asked for to finish. Each attempt receives the remaining deadline. A retry or cascade step does not start when the time left is less than its predicted TTFT.

### 12.2 Retries and fallbacks

- Retry rules follow the error class (§6.5): at most 2 retries on the same backend, with full-jitter backoff, sleep = uniform(0, min(5 s, 200 ms × 2^attempt)). A `Retry-After` is honored when it fits the deadline.
- A retry budget per backend (a token bucket allowing retries for 10% of requests per minute) prevents retry storms.
- The fallback chain is the decision's remaining feasible candidates in utility order. Each fallback re-runs the reservation (§11.2) and approval rules. In `fail_fast` mode, fallbacks skip candidates that would need approval.
- Nothing is retried after bytes reach the client (§12.7).

### 12.3 Circuit breakers

- One breaker per (backend, model), over the last 60 s or the last 50 calls.
- It opens at a failure rate of 50% or more over at least 10 calls, after 5 consecutive failures, or after 3 failed health probes.
- It stays open 30 s, doubling on each repeated trip up to 5 minutes. Half-open lets one probe through, a real request for APIs or a health probe for local backends, and success closes it.
- Errors marked `counts against breaker` in §6.5 and TTFT timeouts count; client errors and rate limits do not.
- State is exported as `switchyard_breaker_state` (§13.2).

### 12.4 Rate limiting

- **Upstream.** Token buckets per (provider, model) for requests per minute and tokens per minute, sized from config. Response headers shrink them adaptively: OpenAI's `x-ratelimit-remaining-*` and `x-ratelimit-reset-*`, and Anthropic's `anthropic-ratelimit-*-remaining` and `retry-after`. Header names live in one table per provider; verify them in M3.
- A bucket that cannot admit a request within its latency budget makes the model infeasible (`rate_limited`, §7.4) instead of queueing silently.
- **Clients.** Per-key requests per minute, tokens per minute and concurrent requests, answered with 429 and `Retry-After`.

### 12.5 Admission control and load shedding

- **Per backend.** At most `max_inflight` requests (default 1.5 × the backend's `max_num_seqs` when its launch profile sets one, otherwise 64). Requests above that count as queued in the latency prediction. Above `max_queue` the backend is infeasible, so traffic spills elsewhere.
- **Global.** At most 512 requests in flight by default.
- **Size limits.** Body up to 20 MB, up to 2,000 messages, up to 256 tools and up to 2 MB of text per message; larger requests get 413.
- **Shedding.** When event-loop lag passes 200 ms (measured by a timer-drift monitor) or the global cap is reached, new requests get 503 `overloaded` with `Retry-After` of 1–5 s. Apps with `priority: high` are shed last.

### 12.6 Hedged requests

Hedging is opt-in per app: `hedge: {enabled, after_ms, max_extra_cost_usd_per_day}`. If the primary has no first token after `after_ms` (default: its predicted p90 TTFT), the second-best candidate is fired too. The first to produce a first token (streaming) or a full answer (non-streaming) wins, and the other is cancelled. Both are reserved against budgets, and the loser's partial cost is settled, since APIs may bill input tokens for cancelled calls. E8 measures the tail-latency gain against the extra cost.

### 12.7 Streaming failures

- **Before any byte reaches the client**, retry and fallback are transparent.
- **After bytes are sent**, a retry would duplicate content, so the stream ends with an error. OpenAI-format clients get a final `data: {"error": {...}}` line with code `stream_interrupted`, which the OpenAI SDK raises as an API error. Anthropic-format clients get an `event: error` with an `api_error`.
- **Buffered cascades** can fail over invisibly, because nothing has been sent yet.
- **Continuation** (stretch, off by default): send the partial output as an assistant prefill to a fallback model that supports prefill, and keep streaming. Recorded as the transform `continuation`.

### 12.8 Loop protection

Runaway agent loops are stopped at the gateway. If the same request fingerprint (hash of the last two messages plus tools) repeats 5 or more times within 60 s in a session, or a session exceeds `max_turns_per_session` (default 200) or `max_requests_per_minute` (default 60), further requests get 403 `loop_detected` (§5.6). It is not a 429, because SDKs retry a 429 on their own and would keep the loop going. Counting is per (session, lease). The human is notified, and continuing needs an approval or a new lease: the 403 body carries an `approval_id`, and approving it resets the count for that session. A fake runaway agent tests this (§20.7).

### 12.9 Performance and overhead budget

Overhead is measured by E1 against a fake upstream with zero latency.

| Stage | Budget per request |
| --- | --- |
| Auth, parse, canonicalize | 0.6 ms |
| Token estimates (cached per message) | 0.5 ms |
| Embedding of the routing text, when not cached | about 5 ms; measured in E1, kept off the event loop |
| Constraints, predictors, policy | 1.5 ms |
| Reservation, approvals check | 0.2 ms |
| Ledger and metrics, off the request path | 0.1 ms on the path |

Techniques:

- uvloop and the standard library's `json` (ADR 0030); several `httpx.AsyncClient`s used in turn for each backend over plain HTTP, so that no keep-alive pool grows large, and one client speaking HTTP/2 for APIs over HTTPS (ADR 0034).
- Tokenizers and the embedder load at startup. The embedder runs in ONNX Runtime on a dedicated thread pool, with micro-batching of up to 16 texts or 2 ms, int8 weights when E1 shows the quality cost is negligible, and an LRU cache by text hash.
- Trusted internal objects skip validation (`model_construct`). Nothing on the request path reads the database.
- **Fast path.** When the inbound and upstream formats match, SSE lines pass through unchanged, parsed only for usage and tool-call deltas.
- py-spy flame graphs for E1 are saved in `docs/results/` where py-spy can run, and where it cannot, as on macOS, where it needs root, `make profile` saves a pyinstrument profile of the routed gateway at E1's load to `docs/results/e1-profile/` (ADR 0034). The nightly CI job (§17.5) runs this benchmark against the fake upstream at the current commit and at the last release, in turns on one machine, and fails if the overhead grew by more than 20%, because the same commit measured up to 43% more on one night's machine than on another's (ADR 0021); on pull requests it does not run, because shared runners are noisy.

### 12.10 Shutdown and hot reload

- **SIGTERM:** `/readyz` turns false, in-flight streams get up to 30 s to finish, then the ledger is flushed, sessions, checkpoints, cached answers and the daily audit spend are persisted, and the process exits.
- **Hot reload:** a file watcher (`watchfiles`) re-reads config, validates it (schema plus semantic checks: referenced models exist, paid models are priced, policies are valid, routers load), builds a new immutable config object and swaps it atomically. Only the sections read afresh at request time (`apps`, `policies`, `context`, `evals`, `lifecycle`, and `approvals`, `leases` and `pacing` apart from their fields built at startup) are applied at once; any other changed section, or a changed catalog file, which is watched too, makes the gateway restart itself under `switchyard serve` once the whole new config passes the startup checks, a new port is free and TLS files exist, finishing its requests, saving its state and re-executing the same command, unless `server.restart_on_config_change` is false, when the change waits for a manual restart. The watcher does the same on the day that a price in the catalog changes, which no file shows (§8.2). The audit event names what was applied and what restarted or waits (ADR 0029). Requests in flight keep the app settings they resolved when they started. A bad config keeps the old one, logs the error without the refused values, increments `switchyard_config_reload_failures_total` and writes an audit event.

## 13. Observability

The ledger is the system of record for every request, decision and dollar; Prometheus metrics and OpenTelemetry traces are views for operating it; and the decision explorer answers “why did this request go there?” in one page.

### 13.1 Ledger schema

SQLite in WAL mode (`synchronous=NORMAL`, `foreign_keys=ON`, `busy_timeout=5000`), defined with SQLAlchemy 2.0 Core and migrated with Alembic (`switchyard db migrate`). JSON is stored as TEXT, so Postgres can be swapped in later without schema changes. Money columns are integer nanodollars (§8.1).

```sql
CREATE TABLE requests (
  id TEXT PRIMARY KEY,                    -- ULID
  received_at TEXT NOT NULL,              -- ISO-8601 UTC
  app TEXT NOT NULL, key_id TEXT NOT NULL, session_id TEXT, lease_id TEXT,
  inbound TEXT NOT NULL, requested_model TEXT NOT NULL, stream INTEGER NOT NULL,
  task TEXT, prompt_family TEXT, sensitivity TEXT NOT NULL,
  policy_name TEXT, policy_version TEXT, router_version TEXT,
  catalog_version TEXT, config_hash TEXT NOT NULL,
  cache_result TEXT NOT NULL,             -- miss | exact | semantic
  final_model TEXT, status TEXT NOT NULL, error_code TEXT, http_status INTEGER NOT NULL,
  input_tokens INTEGER, cached_input_tokens INTEGER, cache_write_tokens INTEGER,
  output_tokens INTEGER, reasoning_tokens INTEGER, usage_estimated INTEGER NOT NULL DEFAULT 0,
  est_cost_nusd INTEGER, cost_nusd INTEGER, gpu_alloc_nusd INTEGER, cache_savings_nusd INTEGER,
  ttft_ms INTEGER, total_ms INTEGER, overhead_us INTEGER,
  tags_json TEXT
);
CREATE INDEX requests_app_time ON requests(app, received_at);
CREATE INDEX requests_session_time ON requests(session_id, received_at);

CREATE TABLE decisions (
  request_id TEXT PRIMARY KEY REFERENCES requests(id),
  trace_json TEXT NOT NULL,               -- section 7.10
  chosen_model TEXT, plan_type TEXT,
  propensity REAL NOT NULL DEFAULT 1.0, explored INTEGER NOT NULL DEFAULT 0,
  snapshot_hash TEXT NOT NULL
);

CREATE TABLE attempts (
  request_id TEXT NOT NULL REFERENCES requests(id), n INTEGER NOT NULL,
  step INTEGER NOT NULL DEFAULT 0,        -- cascade step
  backend_id TEXT NOT NULL, model TEXT NOT NULL, started_at TEXT NOT NULL,
  ttft_ms INTEGER, total_ms INTEGER, status TEXT NOT NULL, error_class TEXT,
  input_tokens INTEGER, cached_input_tokens INTEGER, cache_write_tokens INTEGER,
  output_tokens INTEGER, reasoning_tokens INTEGER,
  est_cost_nusd INTEGER, cost_nusd INTEGER, cache_savings_nusd INTEGER,
  gpu_seconds REAL, gpu_alloc_nusd INTEGER, energy_j REAL,
  provider_request_id TEXT,
  transforms_json TEXT,                   -- translation losses, section 6.3
  PRIMARY KEY (request_id, n)
);

CREATE TABLE budget_events (
  id INTEGER PRIMARY KEY, budget_id TEXT NOT NULL, request_id TEXT,
  kind TEXT NOT NULL CHECK (kind IN ('reserve','settle','release','overrun','adjust')),
  amount_nusd INTEGER NOT NULL, at TEXT NOT NULL
);
```

Other tables, with their key columns:

| Table | Key columns |
| --- | --- |
| `payloads` | request ID, zstd-compressed request and response JSON, `redacted` flag |
| `feedback` | (request ID, source), label, score, reason, comment, time |
| `labels` | item or request ID, task, model, labeler (`human`, `judge`, `verifier` or `eval`), verdict or score, rubric version, time; the training and calibration set (§7.5, §14.5, §14.10) |
| `verifier_results` | request ID, step of the cascade or the finish check, verifier, score, passed, details |
| `judge_audits` | request ID, judge model, rubric version, score, label, cost |
| `request_embeddings` | request ID, embedder version, float16 vector (768 bytes); kept 180 days for replay (§14.8), and never stored for apps with `store_content: none` (§16.3) |
| `sessions` | session key (which holds the app and lease), app, times, turns, current model and family, per-model prefix state and recent request times JSON |
| `compactions` | session key, span start and end, span hash, compactor prompt version, summary, created time |
| `cache_entries` | key hash, type (exact or semantic), scope, app, question and float32 embedding (for semantic), zstd-compressed response, size, created time |
| `prompt_roles` | (app, role), hash of the tool names, keyed hashes of the runs of three words that the role's prompts share, state JSON; what the gateway knows a role by (§7.2) |
| `ui_sessions` | SHA-256 hash of the admin session token, key ID, CSRF token, expiry |
| `gateway_state` | name, value JSON, updated time; the hit model, the daily audit spend, the model that has proved itself on each role and the roles that left one (§7.5), and which of an app's last sessions had a new role (§7.2) |
| `budgets`, `leases`, `approvals`, `api_keys`, `policies`, `audit_log` | as described in §5.5 and §11 |

The writer batches inserts every 250 ms or 500 rows in one transaction. If the queue passes 50,000 rows, payload rows are dropped first (counted in a metric), never request, decision or attempt rows. If it still passes 200,000, admission control sheds new requests (§12.5) until the writer catches up. Budget events skip the queue entirely (§11.2).

### 13.2 Metrics

Prometheus at `/metrics`, all prefixed `switchyard_`. Labels never include request, session or key IDs, and model labels are limited to catalog entries.

| Metric | Type | Labels |
| --- | --- | --- |
| `switchyard_requests_total` | counter | app, inbound, model, location (local or api), status |
| `switchyard_request_duration_seconds` | histogram | app, model, stream |
| `switchyard_ttft_seconds` | histogram | app, model |
| `switchyard_overhead_seconds` | histogram | stage |
| `switchyard_decision_seconds` | histogram | policy |
| `switchyard_tokens_total` | counter | model, kind (input, cached\_input, cache\_write, output, reasoning) |
| `switchyard_cost_usd_total` | counter | app, model, kind (cash, gpu\_alloc) |
| `switchyard_cache_savings_usd_total` | counter | app, model |
| `switchyard_budget_spend_ratio` | gauge | budget |
| `switchyard_lambda` | gauge | app |
| `switchyard_approvals_pending` | gauge | none |
| `switchyard_breaker_state` | gauge: 0 closed, 1 half-open, 2 open | backend, model |
| `switchyard_backend_queue_depth` | gauge | backend |
| `switchyard_backend_kv_cache_usage` | gauge | backend |
| `switchyard_cascade_escalations_total` | counter | task, from\_model |
| `switchyard_response_cache_total` | counter | type, result |
| `switchyard_context_transforms_total` | counter | kind |
| `switchyard_token_estimate_error_ratio` | histogram | model |
| `switchyard_retries_total`, `switchyard_fallbacks_total` | counter | backend, reason |
| `switchyard_loop_detected_total` | counter | app |
| `switchyard_ledger_dropped_rows_total` | counter | table |
| `switchyard_config_reload_failures_total` | counter | none |
| `switchyard_event_loop_lag_seconds` | gauge | none |
| `switchyard_gpu_power_watts` | gauge, from NVML | gpu |
| `switchyard_ratelimit_remaining` | gauge | provider, model, kind (requests, tokens) |
| `switchyard_backend_residency` | gauge: 0 not loaded, 1 asleep, 2 awake | backend, model |
| `switchyard_budget_pace_ratio` | gauge, the share of the limit the pacing curve allows by now | budget |
| `switchyard_decisions_total` | counter | policy, model, task |
| `switchyard_degraded_total` | counter | reason |
| `switchyard_explorations_total` | counter | policy |
| `switchyard_roles_left_total` | counter, the roles that left a model that got worse (§7.5) | app, task, prompt\_family, model |
| `switchyard_role_left_solved_ratio` | gauge, the share of the role's recent sessions that the model had solved when the role left it | app, task, prompt\_family, model |
| `switchyard_new_roles_ratio` | gauge, the share of an app's last 50 sessions that had a role never seen before (§7.2) | app |

### 13.3 Traces

- Each request is a SERVER span `switchyard.request`, with an INTERNAL child `switchyard.route` and one CLIENT child per upstream attempt.
- Attempt spans follow the OpenTelemetry GenAI conventions ([client inference spec](https://github.com/open-telemetry/semantic-conventions-genai)): name `{gen_ai.operation.name} {gen_ai.request.model}`, and attributes `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.response.id`, `gen_ai.response.finish_reasons`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_creation.input_tokens`, `gen_ai.usage.reasoning.output_tokens`, `gen_ai.conversation.id` (the session), `gen_ai.request.max_tokens`, `gen_ai.request.temperature`, `gen_ai.response.time_to_first_chunk`, `server.address`, `server.port` and `error.type`.
- These conventions are still in Development status, so every attribute name lives in `src/switchyard/telemetry/semconv.py` and nowhere else.
- Switchyard's own attributes: `switchyard.policy`, `switchyard.policy_version`, `switchyard.router_version`, `switchyard.decision.chosen`, `switchyard.decision.n_candidates`, `switchyard.cost_usd`, `switchyard.cache` and `switchyard.cascade.step`.
- Prompts and completions never go into spans unless `telemetry.capture_content: true`, which is refused for private apps.
- W3C `traceparent` from clients is accepted and propagated upstream, so traces from instrumented agents (Pydantic AI with Logfire, for example) join Switchyard's spans.
- Export over OTLP to any backend (Jaeger, Tempo, Logfire), or not at all. Sampling is parent-based, at 100% by default.

### 13.4 Logs

structlog JSON to stdout and to `var/logs/switchyard.log` with rotation. Each line has time, level, event, request ID, app and model where relevant. A redaction processor runs last (§16.2). Prompt text appears only with `logging.content: true`.

### 13.5 Dashboards

Grafana dashboards are provisioned from `deploy/grafana/dashboards/*.json`. Prometheus (`deploy/prometheus.yml`) scrapes the gateway and each vLLM server's own `/metrics`, so the fleet panels use vLLM's histograms directly:

| Dashboard | Panels |
| --- | --- |
| Overview | Requests per second, error rate, p50 and p95 latency, cost per hour, cache savings, local versus API share |
| Routing | Decisions by model and task, escalations, `floor_unmet` and `floor_unproved` rates, λ per app, the solved share when a role left a worse model, the share of sessions with a new role, exploration rate |
| Budgets | Spend against the pacing curve for each budget, approvals pending |
| Local fleet | Queue depth, KV-cache use, prefix hit rate, TTFT and TPOT, preemptions, residency, GPU power |
| Providers | Latency, error classes, breaker states and rate-limit headroom per provider |
| Gateway | Overhead by stage, event-loop lag, token-estimate error |

The compose stack in `deploy/compose.yaml` runs the gateway, Prometheus, Grafana and Jaeger on the host's network, each bound to loopback, so the gateway keeps its loopback-only default (§16.7), and every image is pinned by digest.

### 13.6 Admin UI

Server-rendered pages (FastAPI, Jinja2 and plain HTML forms), with no build step and no scripts:

| Page | Shows |
| --- | --- |
| `/ui/` | Today's spend, savings, traffic and alerts, among them each app whose roles cannot be recognized (§7.2) |
| `/ui/decisions` and `/ui/decisions/{id}` | Searchable decisions; the explorer shows candidates, eliminations, the attempt timeline, cost breakdown, stored payload, and a button to dry-run the request under another policy |
| `/ui/approvals` | The inbox: approve or deny with a note and an optional standing scope |
| `/ui/budgets` | Budgets against pacing curves |
| `/ui/policies` | Stages, gate reports, and a promote button that creates a promotion approval |
| `/ui/backends` | Health, queue, residency |
| `/ui/sessions/{id}` | Session state and its requests |
| `/ui/evals` | Links to generated eval and benchmark reports |

Login takes the admin key and sets an HttpOnly, SameSite=Strict session cookie. Every form carries a CSRF token. Logins are kept by a hash of their token in `ui_sessions`, so they outlive a restart, and end at logout, at expiry or when their key is revoked.

### 13.7 Retention and export

- Defaults: requests, decisions and attempts 180 days; payloads 30 days, or each app's `payload_retention_days`, where 0 means never stored; request embeddings 180 days (§14.8); feedback, labels and the audit log forever.
- `switchyard ledger export --since 2026-11-01 --out var/exports/` writes Parquet partitioned by day, for training and DuckDB analysis.
- A nightly job exports, runs an incremental vacuum, counts the router's labels again (§7.5), and writes a daily summary (spend, savings, top apps, anomalies, among them each role that left a model that got worse (§7.5) and each app whose roles cannot be recognized (§7.2), and the audit head hash) to `var/reports/daily/<date>.md`, optionally posted to the notification webhook.

## 14. Evaluation

Evaluation runs every item against every candidate model once, caches the answers, and derives everything else from that matrix: router training labels, offline policy comparisons, cascade thresholds and promotion gates, all with confidence intervals.

### 14.1 Datasets and suites

A suite is a named set of items with a scorer and an acceptability rule. Before using a public suite, record its license and URL from its dataset card in `datasets/cards/<suite>.md`, and skip it if the license forbids this use.

| Suite | Source | Default sample | Task | Scorer |
| --- | --- | --- | --- | --- |
| `smoke` | Synthetic, generated in the repo | 60 | mixed | exact, schema |
| `routerbench` | [RouterBench](https://huggingface.co/datasets/withmartian/routerbench) precomputed responses | all | mixed | provided correctness |
| `gsm8k` | `openai/gsm8k` test split | 250 | reason | numeric |
| `math500` | `HuggingFaceH4/MATH-500` | 200 | reason | math equivalence |
| `mmlu_pro` | `TIGER-Lab/MMLU-Pro` | 300, stratified by subject | qa | multiple-choice letter |
| `ifeval` | `google/IFEval` | 200 | chat | programmatic instruction checks |
| `humaneval_plus`, `mbpp_plus` | EvalPlus | 164, 200 | code | unit tests in the sandbox (needs H4) |
| `bfcl` | Berkeley Function Calling Leaderboard: simple, multiple and parallel | 300 | tool\_step | AST match |
| `arena_hard` | Arena-Hard-Auto prompts | 150 | chat | pairwise judge against a reference |
| `extract_synth` | Synthetic news-style extraction from templates with known fields | 300 | extract | schema validity and field F1 |
| `agentloop` | In-repo tool environment (§14.1.1) | 40 tasks | plan, tool\_step | final-state grader |
| `personal_trading`, `personal_lha` | Captured traffic from H6, never committed | grows | per family | verifiers, and judge against the original answer |

- `smoke`, `extract_synth` and `agentloop` cost nothing to build. `routerbench` costs nothing to use: its card states no license, so it is used locally and never redistributed. Its responses come from its own fixed set of 2024-era models, so it exercises predictors and router metrics offline (E5) but says nothing about the configured models.
- Samples use fixed seeds and stable item IDs.
- **Capturing personal traffic.** With `capture: true` on an app, payloads are stored. `switchyard dataset build --app trading --since 14d` removes exact and near duplicates (embedding similarity of 0.98 or more), drops private items unless the judge is local, and writes a suite whose reference answer is the response the agent actually used. These suites never leave the machine (§16.3).

#### 14.1.1 AgentLoop suite

- **World.** A deterministic, in-process back office for a small shop, with seeded JSON state. Tools: `search_orders(customer)`, `get_order(id)`, `refund(order_id, amount)`, `update_address(customer, address)`, `send_email(to, subject, body)` (writes to an outbox; nothing is sent), `calculator(expr)`, `kv_get`, `kv_set` and `read_doc(name)`. Looking up an order or a customer's orders also shows the customer's email address, which is the only way an agent learns one.
- **Tasks** are YAML: an instruction, a state seed, allowed tools, `max_steps` (default 15), final-state predicates (for example, order 1042 refunded exactly $23.50 and one outbox email to `alice@example.test` mentioning the refund, with no other state change) and forbidden actions (such as refunding more than the order total).
- **40 tasks in 4 levels:** 1–2 steps; 3–5 steps; 6–10 steps with distractors; and long-context tasks that require reading documents. A fifth level holds variants generated from world seeds (§14.11), which are harder, including sums worked without the calculator.
- **Oracle check.** Every task ships a scripted tool sequence that solves it, and CI runs every oracle against its grader. A task without a passing oracle is a broken task.
- **Runner.** `switchyard agentloop run --policy <name> --tasks all` is a minimal tool-calling loop in the OpenAI chat format against Switchyard, running as app `eval`. It speaks the format over httpx, as the eval runner does, so the command needs no SDK installed. It uses one session per task and one lease per run, and stops at a final answer or `max_steps`. A request that finds no money left or no model within reach ends the run with the tasks it has finished (ADR 0040). A refused call fails a task only when it calls a tool the task did not give or refunds past what is left of an order, and a plain error, such as an unknown order number, lets the agent recover.
- **Metrics:** success rate, cost per success, steps, tokens, escalations, cache hit rate and time per task, each with confidence intervals.

### 14.2 Suite file format

```yaml
name: gsm8k
version: 1
source: {hf: openai/gsm8k, config: main, split: test, revision: <commit-sha>}
license: <copied from the dataset card>
sample: {n: 250, seed: 7}
task: reason
prompt:
  system: "Solve the problem. End with 'Answer: <number>'."
  template: "{question}"
gold: "{answer_number}"
scorer: {type: numeric, extract: "Answer:\\s*(-?[\\d,.]+)", tolerance: 1.0e-6}
acceptable: "score == 1"
params: {temperature: 0, max_output_tokens: 1024}
```

An item has an ID, messages (or prompt fields), optional tools and schema, an optional gold answer, and metadata such as difficulty and subject.

### 14.3 Matrix runner and spend guard

```bash
switchyard eval run --suite gsm8k \
  --models local/qwen3.8-27b,anthropic/claude-haiku-5-5,fake/small \
  --repeats 1 --concurrency 16 --max-usd 3.00 --out results/evals/<run_id>/
```

- Calls go through the gateway as app `eval` with pinned models, so evals exercise the same code paths and ledger as production. By default `eval run` uses the gateway already serving on the configured port, or else starts an in-process one from the configured file, so budgets never live in two processes at once; `--gateway-url` points it at another.
- **Response cache.** Answers are cached by (model, upstream model and revision, rendered request, parameters, repeat index) in `results/cache/responses.sqlite`, so re-runs and new scorers cost nothing. Costs are recomputed from the stored token counts with the current catalog, so a price change never forces a re-run.
- **Output.** `matrix.parquet` with run ID, suite, item ID, model, repeat, response text, tool calls, token counts, cost, TTFT, total time, score, acceptability, scorer version and judge fields; plus `run.json` with config, git SHA, versions, hardware, times and totals.
- **Spend guard.** Paid calls need `SWITCHYARD_ALLOW_PAID=1`. A call is paid unless its provider is `kind: fake`; a fake provider with `simulate_paid: true` counts as paid, which is how the guard itself is tested (M6). Before each one, the runner reserves its worst-case cost against the smaller of `--max-usd` and what is left of `SWITCHYARD_DEV_BUDGET_USD`. Development spend persists across runs in `var/dev_spend.json`, updated under a file lock, and calls are refused once it is used up. A pre-flight estimate (items × models × estimated cost) aborts the run if it exceeds the cap, unless `--yes` is given.
- Runs resume: finished (item, model, repeat) cells are skipped. Temperature is 0 where the model allows it, seeds are recorded, and nondeterministic models get repeats.

### 14.4 Scorers

| Scorer | Used by | Output |
| --- | --- | --- |
| `exact`, after normalizing case and whitespace | short answers | 0 or 1 |
| `numeric`, regex extraction with a tolerance | gsm8k | 0 or 1 |
| `math_equiv`, sympy parse and simplify, falling back to strings | math500 | 0 or 1 |
| `mcq`, letter extraction with several patterns | mmlu\_pro | 0 or 1 |
| `ifeval`, one programmatic check per instruction, strict and loose | ifeval | share passed, all passed |
| `code_tests` in the sandbox | humaneval\_plus, mbpp\_plus | pass@1 |
| `ast_match`, function name and normalized arguments | bfcl | 0 or 1 |
| `schema_fields`, JSON Schema validity and per-field match | extract\_synth, personal | valid, F1 |
| `judge_pairwise` against a reference | arena\_hard, personal | win, tie, loss |
| `judge_rubric`, 1–10 | open-ended items | score |
| `final_state` | agentloop | pass, partial credit |
| `fact_recall`, planted facts found after normalizing numbers and names, plus a length limit | synth\_summary | recall, within limit |

Each suite defines acceptability as an expression over scorer outputs, for example `score == 1`, `f1 >= 0.95 and valid`, or `judge in ('win', 'tie')`. The router learns the probability of acceptability.

### 14.5 LLM judge and calibration

- The judge model is configurable. By default it is the strongest available API model, but private suites must use a local judge so data stays on the machine.
- Rubric prompts are versioned files in `src/switchyard/core/rubrics/`. 'rubric_v1' reads the last user message, 'rubric_v2' also the request's instructions and every tool call and result, and 'rubric_v3', the default for audits and labels, also the tools the request offered and the format it asked for, and it shortens a long request in its middle, keeping its tool calls and results longest (ADR 0035).
- **Pairwise judging swaps positions:** the candidate wins only if it wins in both orders, loses only if it loses in both, and otherwise ties. The position-consistency rate is reported.
- **Biases are reported**, not ignored: the correlation of length difference with win rate (with an optional length-controlled adjustment), and same-family judging, which is avoided where possible.
- **Calibration against a human (H5, optional).** `switchyard label start --app lha --n 150` shows answers the gateway captured, blind and in an order a seed fixes, with exactly what the judge reads, and records the human's verdicts as labels with the source 'human'; `switchyard label judge` grades the same answers with the judge through the spend guard, and `switchyard label report` compares the two. A model's review of the answers, recorded with the source `model_review`, is compared with the judge the same way, but it never teaches the router and never counts as calibration against a human. The report gives agreement, Cohen's κ and a confusion matrix. Judge results count as calibrated only at κ ≥ 0.6; below that the rubric is revised. Without human labels, calibration is automatic: every item that has a code scorer is also judged with the gold hidden, and the judge's verdicts are compared with the scorer's, giving the same agreement, κ and confusion matrix per task. At κ ≥ 0.6 the judge is marked `auto-calibrated` and may score families that have no code check. Agreement on checkable tasks does not prove agreement on open-ended ones, so those scores stay labeled `auto-calibrated`, never `human-calibrated`.
- Judge calls are cached by (judge model, rubric version, item, candidate hash, reference hash), and their cost is tracked like any other.

### 14.6 Statistics

- Per-model acceptability with Wilson 95% intervals.
- Paired comparisons on the same items: paired bootstrap with 10,000 resamples for differences in quality and cost, McNemar's exact test for binary outcomes, and Holm–Bonferroni across multiple comparisons.
- Two groups that share no items, such as the sessions a model solved and the ones it failed: the chance that a value of one is above a value of the other, with a tie counting half and a percentile bootstrap over both.
- Non-inferiority, used by the gates: the upper 95% bound of (live quality − candidate quality) is at most δ = 1 point.
- Sample size, from the McNemar power formula (§22.1): with 15% discordant pairs, detecting a 5-point difference at 80% power and α = 0.05 needs about 470 paired items, and a 3-point difference about 1,300. Reports say when a comparison is underpowered.
- Stochastic outputs get 3 repeats, and variance is reported.

### 14.7 Router metrics

All router metrics are computed from the matrix, so any policy can be scored offline without new model calls.

- **Quality–cost curve.** Sweep the policy's knob (λ or thresholds) to get (mean cost, mean quality) points and their Pareto frontier. The area under it is normalized between the cheapest and the most expensive single model.
- **PGR, APGR and CPT** (RouteLLM, for two models): PGR = (q\_router − q\_weak) / (q\_strong − q\_weak); APGR is PGR averaged over the share of calls sent to the strong model from 0 to 100%; CPT(x%) is the smallest such share that reaches PGR of x%.
- **Multi-model form:** cost to reach 95%, 98% and 100% of the best single model's quality, and savings at equal quality.
- **Oracle and regret.** The oracle sends each item to its cheapest acceptable model, giving an upper bound; regret is oracle quality minus router quality at equal cost.
- **Calibration:** expected calibration error over 15 equal-mass bins, Brier score and reliability diagrams per model.
- **Baselines:** always-cheapest, always-best, random mixes (their expected curve), rules and prior-only.
- Every metric comes with a bootstrap interval over items.

### 14.8 Online evaluation and off-policy estimates

- **Online signals:** verifier results, feedback, implicit rejects (the same request repeated within 60 s in a session, or a parse error the client reports), and judge audits of a sample of non-private traffic (`judge_audit_rate`, default 2%, budget-capped, single-answer rubric), which never includes the `eval` app, whose answers its eval scores.
- **Replay.** Logged requests are re-routed under a candidate policy using their stored features and snapshots. Routing embeddings are kept in `request_embeddings` (float16, 768 bytes each) for 180 days so k-NN routers can be replayed.
- **Off-policy estimates.** On logged exploration data with propensities, the value of a new policy is estimated with IPS, self-normalized IPS and doubly robust estimators, using the offline predictor as the direct model (formulas in §22.1). Unit tests on synthetic bandit data with known true values check that each estimate's interval covers the truth.
- **Drift.** A weekly population stability index on task mix, length distribution and occupancy of up to 32 embedding clusters (k-means fitted on training data), with fewer clusters when a week holds fewer than 20 requests per cluster, because PSI over thin buckets is large from sampling noise alone. Above 0.2 it alerts and suggests re-labeling. Calibration drift is tracked as rolling ECE on audit labels, which alerts above 0.1 once 100 audits back it.
- **Nightly loop:** export, rebuild labels, retrain candidates, run the offline report and the preview, and create a draft for promotion. Promotion then follows §11.6: automatic once every gate passes, unless `lifecycle.promotion` is `manual`. The candidates retrained nightly are the bandit posteriors, whose off-policy estimates are the draft's offline gate report, passing when the doubly robust lower bound is within one point of the live policy's mean reward, and the offline predictors are retrained by `switchyard router bootstrap`.

### 14.9 Promotion gates

| Gate | Pass rule |
| --- | --- |
| Offline quality | Upper 95% bound of the quality drop against live is at most 1 point, on the held-out matrix weighted by each app's traffic mix, where held out means judged by a predictor trained without the item's template, in template folds that test every template once |
| Offline cost | Mean cost at or below live, and not higher at 95% confidence |
| Calibration | ECE at most 0.05 for each model with at least 200 labels on templates the router saw, and at most 0.10 on templates it never saw, which is how the bootstrap judges, because a held-out template can move a model's pass rate by half |
| Shadow | At least 500 requests or 3 days, no constraint violations, projected cost within 10% of the offline estimate |
| Canary | Sequential non-inferiority on verifier pass rate and reject rate, with no guardrail breach |
| Human | A promotion approval (H7), only with `lifecycle.promotion: manual` |

### 14.10 Labeling tool

`switchyard label` is a keyboard-driven terminal tool built on `rich`. It shows items blind (pairwise or single), resumes where it stopped, and writes verdicts to a `labels` table with labeler `human`. The labels calibrate the judge and also serve as gold labels for training.

### 14.11 Synthetic workloads and the router bootstrap

The router trains without the human. You write generators for synthetic task families that mirror the target workloads, run every enabled model on them, grade the answers with code, and train on the results, all through one resumable command: `switchyard router bootstrap`.

**Synthetic prompts, real outcomes.** Generators MAY invent prompts and their gold answers. They MUST NOT invent results: every label comes from running a model (a fake, in tests) and scoring its answer. A label written, guessed or simulated for a real model is fabricated data, and a router trained on it would only learn your guesses.

- Generators live in `src/switchyard/evals/synth/`, one module per family, seeded and deterministic: `switchyard eval synth --family <name> --n <count> --seed <seed>` writes the same suite every time, so generated items are never committed.
- **Answer first.** Each generator draws the answer (fields, a label, a number, a tool call, a set of facts), then renders a prompt that implies it, so the gold is exact by construction and the scorer is code.
- **Templates are the unit of splitting.** Every item records its template ID, and the train, validation and test splits never share a template, so the test set measures generalization to unseen phrasings. 20% of templates are held out.
- **Difficulty knobs** per family (steps, distractors, document length, schema depth, how subtle the cues are) are recorded on each item. A pilot of `pilot_items` per family on every enabled model checks the spread, and the knobs are retuned until each family has items the cheapest model passes and items only the strongest passes. A family that every model passes, or every model fails, teaches the router nothing.
- Variety comes from templates, vocabularies and sampled values. When a local model is served (H3), it MAY paraphrase prompts while the gold stays fixed. API models never write suite content.

| Family | Mirrors | Gold and scorer |
| --- | --- | --- |
| `synth_extract` | Entities and numbers from news- and filing-style text; extends `extract_synth` | Planted fields; `schema_fields` |
| `synth_classify` | Sentiment, topic and urgency labels, with cues of varying subtlety | Planted label; `exact` |
| `synth_reason` | Multi-step arithmetic on portfolios, orders and schedules | Computed number; `numeric` |
| `synth_json` | Answers that must fit nested JSON Schemas of growing size | Schema and planted values; `schema_fields` |
| `synth_tools` | Choosing a tool and its arguments among 3 to 30 function schemas | Planted call; `ast_match` |
| `synth_summary` | Summaries of documents with planted key facts and a length limit | Planted facts; `fact_recall` |
| `synth_longctx` | Questions about facts buried in documents of 4K to 128K tokens | Planted facts; `exact` |
| `synth_code` | Small functions with generated unit tests (needs H4) | Tests; `code_tests` |
| `agentloop` variants | More AgentLoop tasks generated from world seeds (§14.1.1) | Oracle-checked final state; `final_state` |

The bootstrap, step by step:

1. Generate the synthetic suites (`items_per_family`, default 500) and load the public suites (§14.1).
2. Run the pilot and retune difficulty.
3. **Run the matrix within budget.** Free models (local and fake) answer every item. Paid models answer a sample: a first round in which each family spends an equal share of the pre-flight estimate (§14.3), with answers already in the response cache counted as free, then rounds of uncertainty sampling on the items where the current predictor is least sure which models pass. Rounds stop when `bootstrap.max_usd` is spent, or when held-out APGR improves by less than 0.01 in two rounds in a row.
4. Grade with code scorers, and with the judge only for items that have no code check, once it is auto-calibrated (§14.5). An item a model cannot accept, such as one longer than its window, is recorded as infeasible, not as a failure.
5. Train `prior`, `knn`, `logreg`, `mlp` and `mf`, calibrate each on the scores that its copies gave the templates they never saw in the template folds, with each fold's own maps fitted on the other folds so that the calibration is judged out of sample, and choose the one with the best held-out APGR among those that pass the ECE gate. The same items also train the task classifier (§7.3) and the output-length model (§8.5).
6. Gate the winner against always-cheapest, always-strongest, random and prior-only routing on held-out templates and public suites (§14.7, §14.9), where every template is held out once, in one of five template folds, and each item is judged by a copy of the predictor trained without its template, while the copy that would go live trains on the usual split. If it passes, it is promoted as the first live router (§11.6). If not, the `prior` policy stays live and the report says why.
7. Write `docs/results/bootstrap/` with the matrix summary, router metrics with intervals, and the spend.

- **Budget.** Paid calls stop at `evals.bootstrap.max_usd` (default 25) and never exceed what is left of `SWITCHYARD_DEV_BUDGET_USD`. Re-runs cost nothing for answers already in the response cache.
- **Without keys (no H2)**, the bootstrap runs on fakes and local models only. API models then keep their catalog priors, and after launch the online loop (§14.8) learns them from real traffic, by its audits within their budget and by the sessions on which an app tries cheaper models (§7.9).
- **New models.** When a model is added to the catalog, the nightly loop runs the bootstrap for that model alone, on a stratified sample within the same caps, before it serves routed traffic.
- In CI the whole pipeline runs on the two fakes and must recover the planted skill table (§20.3).

## 15. Benchmarks

Ten experiments (E1–E10) measure efficiency and cost under a fixed method, and every published number traces back to a saved run with its command, hardware and versions.

### 15.1 Method

- **Load.** Open-loop load (Poisson arrivals at a set rate, or a recorded arrival trace) for latency, which avoids coordinated omission. Closed-loop concurrency sweeps only for peak throughput. Each result says which it used.
- **Steady state.** Discard the first 60 s or 50 requests, measure at least 5 minutes per point, and repeat each point 3 times. Report the median of repetitions and their spread.
- **Recording.** Latencies go into HdrHistogram at microsecond resolution; report p50, p90, p99 and p99.9.
- **Metrics.**
  - TTFT, TPOT, ITL and end-to-end latency.
  - Throughput: output tokens, total tokens and requests per second.
  - Goodput: the share and rate of requests meeting every target. Interactive targets are TTFT ≤ 1 s and TPOT ≤ 50 ms; batch is end-to-end ≤ 30 s.
  - GPU utilization and memory, via NVML.
  - Energy per output token: NVML's total-energy counter where the GPU has one, otherwise power sampled at 10 Hz and integrated, divided by output tokens.
  - Fully loaded cost per million tokens at the measured utilization (§8.7).
- **Environment capture.** GPU model, driver, CUDA, vLLM version, model revision, the rendered launch command, CPU, RAM, OS, Python version, git SHA, config hash and GPU temperature.
- **Tools.** `vllm bench serve` for engine-level sweeps, GuideLLM optionally for latency-target sweeps, and `switchyard bench` for end-to-end runs through the gateway, which routing experiments need.
- **Fairness.** The same seeded prompts and the same hardware for every config, with configs interleaved where possible to cancel drift.

### 15.2 Results provenance

- Every run writes `results/<experiment>/<run_id>/`: `manifest.json` (command, config hash, git SHA and dirty flag, environment capture, times, seeds, of which everything known at the start is written at the start, with the status `unfinished`), raw data as Parquet or JSONL, `summary.json` (metrics with intervals) and plots.
- `switchyard report publish <run_id>` copies the summary and plots to `docs/results/<experiment>/`. It refuses when the tree was dirty during the run or the manifest is incomplete.
- README tables are generated from `docs/results/*/summary.json` by `switchyard report readme`, never typed by hand. A CI check regenerates them and fails on any difference.
- The docs that a newcomer reads stay short. A test refuses a paragraph of more than 120 words in `README.md`, `PROGRESS.md`, `docs/guide.md`, `docs/writeup.md`, `docs/HANDOFF.md`, `docs/integration.md`, `docs/architecture.md` and `docs/walkthrough.md`, and a README of 8 KB or more (M42).
- Failed or odd runs are kept and labeled, never deleted.

### 15.3 Experiments

| ID | Question | Setup | Key metrics | Needs |
| --- | --- | --- | --- | --- |
| E1 | How much latency does the gateway add? | Fake upstream at 0 ms, direct versus through Switchyard, at concurrency 1, 16, 64 and 256, with embeddings, ledger and tracing each on and off | Added p50 and p99, peak requests per second, CPU per request, overhead by stage | Nothing |
| E2 | How well does each local config serve? | Each candidate model × config (quantization, `max_num_seqs`, prefix caching on and off, batched-token budget), swept over request rate, for three workloads: chat (512 in, 256 out), extraction (2,048 in, 200 out) and agent sessions (6K shared prefix, 300 out) | Throughput, TTFT, TPOT and ITL percentiles, goodput, highest concurrency within targets, joules per token, $/M tokens, VRAM, sleep and wake times | GPU (H3) |
| E3 | What does quantization cost in quality? | One model in BF16, FP8, its publisher's 4-bit checkpoint and its publisher's 4-bit GGUF, each served in turn from a file in `deploy/forms/` (ADR 0042), on smoke, gsm8k, ifeval, bfcl and extract\_synth | Quality differences with paired intervals; quality per dollar and per GPU-second | GPU |
| E4 | When does speculative decoding help? | n-gram and EAGLE-style drafts where the model supports them, from batch 1 to high concurrency | Acceptance rate, TPOT speedup against concurrency, the crossover point | GPU |
| E5 | How good is the router? | Matrix on public and personal suites; policies: each single model, random, rules, prior, knn, logreg, mlp, mf, ladder, cascade, cascade routing, oracle | Quality–cost curves, APGR and CPT, cost at 95%, 98% and 100% quality, ECE, regret, decision time | H2 for paid models; RouterBench and fakes without |
| E6 | What do caching and stickiness save in agent sessions? | Replayed multi-turn sessions (AgentLoop and captured) under: no cache hints; provider caching only; plus breakpoints and cache keys; plus stickiness; plus compaction | Cost per session, cached-token share, TTFT, quality change from compaction | H2 |
| E7 | Does routing help agents? | AgentLoop's tasks, written or from the hard tier, under always-frontier, always-cheap, always-local-medium, `balanced`, `economy`, `cascade`, `escalation` and `finish_check` (§7.11), and under any single model alone (ADR 0043), with leases, in an order that says which arms spend first, and carried on from a run that stopped early when one is named (ADR 0040); plus offline replay of our agents' captured sessions under the same arms | Success rate, cost per success, steps, escalations, sessions moved to the strong model, time per task, the tasks solved, the cost and the models that answered for each tier of tasks on its own, the model to beat, which is the cheapest single model that solved at least 95% of the tasks, each arm against it, always-cheap and always-frontier on the same tasks by McNemar's exact test, and for captured sessions the agreement with the answers the agent's verifier accepted | H2, H3 for local models |
| E8 | How should load spill over? | Simulator (M13), then a live run: mixed interactive and batch traffic at 0.5× to 2× local capacity, under local-first, utility without congestion price, utility with it, and hedging | Interactive p95 TTFT, share meeting targets, cost, local utilization | Simulator: nothing; live: H3 |
| E9 | When does self-hosting beat a hosted API? | The same open model locally (E2 numbers) and through hosted providers via OpenRouter, across workload mixes and cache hit rates | Break-even utilization u\*, monthly volume N\*, sensitivity to GPU price and cache hit rate | E2 and H2 |
| E10 | Is the semantic cache safe? | 300 paraphrase pairs (should hit) and 300 near-miss pairs that differ by a number, entity, negation or date (must not hit), at thresholds 0.90 to 0.99, with guards on and off | False-hit rate, hit rate, chosen threshold | Nothing |

The replay of captured sessions in E6 and E7 sends the captured requests only, in their original order, and scores a step by whether it makes the same tool calls as the answer the agent's verifier accepted. E6's 'no cache hints' is worked out from its provider-caching run by pricing the cached tokens as uncached, because a provider's automatic caching cannot be turned off, and apps' `cache_plans: false` turns off the gateway's breakpoints and cache keys. Switchyard never calls the trading system, its broker tools or its paper or live accounts.

Beside the experiments, `switchyard bench parity` checks that routing changes nothing it should not (M27). It runs each case of a fixed list routed and pinned, on fresh gateways whose app allows one model, through the real Anthropic and OpenAI-compatible adapters in front of the fake server, and compares every request they send by path, headers and body, leaving out each request's own trace headers, so it needs nothing and `make reproduce` repeats it exactly (ADR 0037).

`switchyard bench signs` reads a finished run of E7 and the ledger, and says for each sign of trouble (§7.11) how often a session that the always-cheap arm failed showed more of it than one it solved, because an escalation policy saves the most when its signs mark the sessions that would fail (M28). It calls no model, and `make reproduce` leaves it out, because only the machine that ran E7 holds its sessions.

`switchyard bench finish` asks finish checks (§7.11) about the last answers of the same sessions, through the function that the gateway itself calls, and says how many of the failed sessions each check catches and how many of the solved ones it flags (M33). It compares the checks on one set of tasks, and confirms the best on another that had no part in the choice. For each it works out what the cheap model, the check and the model to beat would solve at best and cost together, and whether that earns a live run, by a rule that was committed before the first paid call (ADR 0046). `make reproduce` leaves it out as well.

`switchyard bench teach` labels every request of a finished run's sessions with how the session's task ended, through `/v1/feedback`, so the router learns from AgentLoop's grader only when it is asked to, and on the ledger that the config names (M32). `switchyard bench labels` compares how much evidence the prior predictor should need before it trusts a prompt family's own record (§7.5), on published results of AgentLoop tasks that several models each played alone (M32). It labels every step of a session with how its task ended, asks the real router under `economy` which model it would send the family's other tasks to, and adds up what that model did on them, once after learning from a random half of every family and once with a new family that it has seen only a few sessions of. It calls no model and is seeded, so `make reproduce` repeats it exactly (ADR 0044). `switchyard bench cold-start` replays what a new install learns from its own traffic (M35). It starts the real router with an empty prior, 200 times over, and sends it the sessions of 300 AgentLoop tasks, two thirds of them from five easy prompt families and one third from a hard one, and then the same mix again. Each session goes whole to the model that the router chooses, succeeds as often as that model did in the published runs that it played alone, costs what a task cost it there, and is labelled at once. The command compares the rules for serving and trying models (§§7.6, 7.9) by the tasks solved and the cost of a task over the first 300 sessions and the next, and by how often they would meet the rule for success of M35's live test. A model that nobody played on the easy tasks is taken to solve them all, at the cost of its hard ones scaled as Claude Sonnet 5.5's was. Three rules, which are that of `v1.2.0`, the one that its review proposed and the default, also play the two situations in which the rule of `v1.2.0` overspends (M39). In one no model reaches the floor, on 100 sessions of each of tau-bench's three domains, where GPT-6 Luna, Claude Haiku 5.5 and GPT-6.1 Terra solve what they did in both published halves of M36 and the dearer models are taken to solve 75% or 80%, at Terra's cost there times how much dearer they were on AgentLoop's hard tasks. In the other a cheaper model arrives after a dearer one has proved itself, either after 60 sessions with an Anthropic key alone or on the ledger of `v1.1.0`, which knows Claude Fable 5.2 alone. Three more play tau-bench's sessions where the dearer models solve 95%, once as they are, once for an app that names Claude Sonnet 5.5 as its reference and once after 60 sessions in which Sonnet proved itself, and the command says whether the default meets each limit that M39 set for it. A last set changes a model on the way (M40), on the mix of a fresh install and for an app with trials on. GPT-6 Luna, which serves the easy families by then, drops to 0%, 50% or 70% on them after 300 or 1,500 sessions, and the command reports how many sessions of a family fail before the router picks another model for it. In another Luna starts to solve 99% of the hard family after 600 sessions, and two more, in which the cheap models solve 88% of the easy tasks or nothing changes over 900 sessions, say what it costs to forget. One more set changes the prompts (M43), which are the same in every other session of a role, and plays them with the default rule and trials on, once with a role known by a hash of its whole prompt, as in `v1.2.1`, and once as the gateway recognizes it (§7.2). They hold a customer's name, the day's date, 40 or 400 words of looked-up text, passages that come back or the details of customers who do, and the roles either have tools of their own or share one set of them and differ in one sentence. The command reports how many sessions fail, what they cost, how many names the router keeps for the roles, how many sessions count for a name that stands mostly for another role and by which session the gateway warns, and says whether the default meets each limit that M43 set for it (ADR 0056). `switchyard bench new-install` plays the same start live. A gateway with an empty ledger and trials on plays AgentLoop tasks in a shuffled order and is told through `/v1/feedback` how each session ended before the next one starts, beside a gateway that has one model and nothing to learn, on the same tasks at the same time, and it reports the verdict of ADR 0050, the cost of a task over each block of sessions and the models that served each role. With `--beside` the one model is not played again, and what it did with the same tasks in an earlier run stands in its place (ADR 0055). `switchyard bench tau-bench` asks whether routing wins on agent work that we did not write (M36). It runs tau-bench, a public benchmark, from a clone at a pinned commit, one of its own processes for each conversation, whose agent, customer and judge reach their models through a door on this machine that holds the spend guard. Its `learn` part has each single model play one half of every domain and labels every conversation with its reward, and its `test` part plays the other half with the same models and with a router that starts from what was learned, and reports the verdict of ADR 0051. Its `default` part plays both halves on a new install with the default config, which learns from its own conversations, beside what GPT-6.1 Terra did with the same tasks in the earlier runs that `--beside` names (M41), and reports the verdict of ADR 0055. `switchyard bench latency` reads the finished calls of hosted models from the ledgers that it is given and says how far off the predicted time of a call was under one guess for every model, under a prior and under the line of §10.5, on calls that none of them has seen (M37). It calls no model, but only the machine that made the calls can repeat it.

### 15.4 Reports and plots

- `switchyard report <run_id>` writes Markdown, HTML (Plotly with its JavaScript embedded, so it works offline) and PNGs (matplotlib) for the README.
- Standard plots:

| Plot | Experiment |
| --- | --- |
| Quality–cost frontier with intervals, per policy | E5 |
| Latency against throughput, and goodput against request rate, per config | E2 |
| Joules per output token per config | E2 |
| Forest plot of quality differences by quantization | E3 |
| Speculative-decoding speedup against concurrency | E4 |
| Waterfall of cost per session from no caching to all optimizations | E6 |
| Success rate against cost per success, per policy, with single models told apart from routed arms | E7 |
| p95 TTFT against load, per spillover policy | E8 |
| Cost per request against utilization, local and hosted, with the break-even point | E9 |
| False-hit and hit rates against threshold | E10 |

- One plotting module fixes a color per model and per policy, uses a colorblind-safe palette, labels units on every axis and always draws intervals.

## 16. Security and privacy

Switchyard holds provider keys and private prompts, so it binds to loopback by default, keeps secrets out of every log and file, routes private data only to local models, and never runs model-written code outside a locked-down container.

### 16.1 Threat model

| Risk | Mitigation |
| --- | --- |
| A leaked client key burns budget | Per-key budgets and rate limits, instant revocation, loop guard (§11, §12.8) |
| Private prompts reach a third party | Sensitivity routing and PII detection (§16.3) |
| Secrets leak through logs, traces, reports or git | Redaction, secret scanning, masked config dumps (§16.2) |
| Model-generated code harms the host | Docker sandbox only (§16.4) |
| Malicious weights or packages | Safetensors only, no remote code, pinned and audited dependencies (§16.5) |
| Someone on the network reaches the admin API | Loopback bind by default; remote access needs keys plus TLS (§16.7) |
| A runaway agent loop | Loop guard and leases (§11.4, §12.8) |
| Prompt injection in a candidate answer sways the judge | Delimited judge prompts that say to ignore embedded instructions; an optional small adversarial check set |

Out of scope: multi-tenant isolation and side-channel attacks. If several people ever share one vLLM server, its `cache_salt` request field can keep their prefix caches apart.

### 16.2 Secrets and log redaction

- Secrets come only from the environment or `.env`, referenced in config as `${env:NAME}`. They are never written to the database, logs, traces or reports. `switchyard config show` masks them to their last 4 characters.
- A redaction processor runs on every log event and exception message. It matches key shapes (`sk-`, `sk-ant-`, `syk_`, `hf_`, AWS key IDs, `Bearer` tokens, JWTs) and has a unit test with sample secrets for each.
- `detect-secrets` runs in pre-commit and CI against a committed baseline.
- Upstream error bodies can echo request content, so they are truncated and redacted before logging.

### 16.3 Data handling and privacy routing

- **Sensitivity levels:**
  - `public`: any configured provider.
  - `internal` (the default): only providers on the app's `allowed_providers` list. The human sets each provider's `data_policy` note in the catalog from that provider's own terms.
  - `private`: local backends only. The data never leaves the machine.
- **PII detection.** A conservative detector (emails, phone numbers, postal addresses, US social security numbers, card numbers that pass the Luhn check, IBANs that pass their checksum, dates of birth, API-key shapes) runs on every request except those of the `eval` app, whose synthetic tasks plant such data on purpose. Its default action raises sensitivity to private. Reversible pseudonymization, replacing PII with placeholders and restoring them in the response, is a stretch option, off by default.
- **Storage.** Each app sets `store_content` to `full`, `redacted` or `none`, with retention per §13.7. With `none`, compaction summaries and response-cache entries live only in memory. What a role is known by (§7.2) is stored as keyed hashes for every app, but only in memory for an app that does not store full content on a gateway that has no secret, because whoever reads the ledger could then find out the words by trying. Personal datasets live in `datasets/personal/` and results in `results/`, both gitignored.
- **Publishing.** Reports contain aggregates only. The report generator refuses to include example text from any app marked `publishable: false`, which is the default for every app.
- **Assumption:** the disk is encrypted by the operating system (for example, FileVault).
- **Deletion.** `switchyard data purge --app <name> --before <date>` deletes payloads, request embeddings, compaction summaries, sessions and cache entries, and records the purge in the audit log.

### 16.4 Eval sandbox

- Model-generated code runs only in Docker, from a `python:3.12-slim` image pinned by digest, with `--rm --network none --read-only --tmpfs /tmp:rw,size=64m --memory 512m --cpus 1 --pids-limit 128 --cap-drop ALL --security-opt no-new-privileges --user 65534:65534`, and a 10 s wall-clock limit per test file. Code goes in through stdin; nothing from the host is mounted.
- Without Docker (H4), code suites are skipped with a recorded reason. They never fall back to running on the host.
- AgentLoop tools are pure in-process functions, with no shell and no network.

### 16.5 Supply chain and weights

- Dependencies are locked in `uv.lock` and audited with `pip-audit` in the nightly CI job and whenever dependencies change.
- Models come from their publishers' Hugging Face organizations, pinned to a commit, loaded as safetensors only, with `trust_remote_code=False` everywhere, including tokenizers.
- Docker images are pinned by digest.
- vLLM lives in its own environment (`.venv-vllm`, or the official image), because it pins its own torch and CUDA. The gateway never imports vLLM.

### 16.6 Provider terms

- OpenAI's, Anthropic's and Google's terms restrict using their outputs to develop competing models. So no model in this project is trained on API output text, including LoRA distillation (§2.2, M17).
- Router and length models train on scores and metadata, such as acceptable or not and token counts, not on output text. That is common practice in routing research, but ADR 0007 must record a check of each provider's current terms, and the training data stays local.
- No attempt is ever made to get around provider rate limits or usage policies, such as rotating keys to exceed limits.

### 16.7 Admin surface

- The server binds to 127.0.0.1. Config validation refuses another address unless `server.allow_remote: true`, auth uses keys, and either TLS is configured or `server.behind_tls_proxy: true` is set.
- `/admin/*` needs the admin scope. Keys are compared in constant time (`hmac.compare_digest`), and login is rate-limited.
- UI pages set a strict Content-Security-Policy (`default-src 'self'; script-src 'none'`) and use no scripts at all.
- Outgoing webhooks are signed. There are no incoming webhooks.
- When the server is reachable remotely, `/metrics` requires a bearer token.

## 17. Repository, stack and conventions

The repo is a single Python package under `src/`, managed with uv, checked by one `make check`, with every runtime path and generated file in a fixed place.

### 17.1 Layout

```text
switchyard/
├── CLAUDE.md  PROGRESS.md  README.md  LICENSE  Makefile  pyproject.toml  uv.lock
├── .env.example  .gitignore  .pre-commit-config.yaml  .secrets.baseline  .importlinter
├── .claude/settings.json
├── .github/workflows/ci.yml  .github/workflows/nightly.yml
├── docs/
│   ├── DESIGN.md  DESIGN_CHANGELOG.md  architecture.md  integration.md  writeup.md  HANDOFF.md  history.md
│   ├── decisions/0001-single-process.md …
│   └── results/<experiment>/          # curated, published results (§15.2)
├── config/
│   ├── switchyard.example.yaml        # committed, complete example (§18.3)
│   └── switchyard.yaml                # local, gitignored
├── catalog/models.yaml                # model facts and prices (§8.2)
├── datasets/
│   ├── suites/*.yaml                  # suite definitions (§14.2)
│   ├── cards/*.md                     # license and source per suite
│   └── personal/                      # gitignored
├── deploy/
│   ├── vllm/<profile>.yaml  llamacpp/<profile>.yaml  forms/<model>.yaml (E3)
│   ├── compose.yaml  prometheus.yml
│   ├── grafana/dashboards/*.json
│   └── capacity/start.sh.example  stop.sh.example
├── scripts/demo.sh                    # end-to-end demo on fakes (M18)
├── src/switchyard/
│   ├── api/            # app, openai_routes, anthropic_routes, admin, ui/templates, ui/static (one stylesheet)
│   ├── core/           # types, ids, hashing, clock (with Deadline), rng, errors, snapshot
│   ├── privacy/        # pii, sensitivity, redaction
│   ├── context/        # tokenizers, estimates, embeddings, fitter, compaction, sessions
│   ├── cache/          # exact, semantic, guards
│   ├── routing/        # features, tasks, constraints, predictors/, policies/, sticky, trace, engine
│   ├── cost/           # catalog, estimate, length_model, accounting
│   ├── governance/     # budgets, reservations, pacing, approvals, leases, lifecycle, audit, notify
│   ├── execution/      # dispatch, cascade, verifiers, validation
│   ├── reliability/    # timeouts, retry, breaker, ratelimit, admission, hedge, loopguard
│   ├── providers/      # base, openai_compat, openai_responses, anthropic, profiles, usage, translate/ (with LOSSY.md), fake/
│   ├── local/          # backends, scraper, latency_model, vram, residency, capacity, launcher
│   ├── telemetry/      # ledger/, migrations/, metrics, tracing, semconv, logging
│   ├── evals/          # suites, synth/, bootstrap, runner, cache, scorers/, judge/ (rubrics/), stats, router_eval, replay, ope, drift, reports/
│   ├── training/       # router_train, length_train, lora_train (M29)
│   ├── bench/          # loadgen, gateway, serving, energy, breakeven, parity, served, quantization, specialist
│   ├── sim/            # engine, workloads, models
│   ├── agentloop/      # world, tools, tasks/*.yaml, graders, oracle, runner
│   └── cli/            # main and one module per command group
├── tests/
│   ├── unit/  property/  contract/  integration/  conformance/  sim/  load/  e2e/
│   └── fixtures/ (smoke.yaml, fake_profiles/, providers/<provider>/*.json, sessions/)
├── artifacts/routers/<name>/<version>/  # gitignored
├── results/                           # gitignored: raw runs, results/cache/responses.sqlite
└── var/                               # gitignored: switchyard.db, logs/, exports/, reports/daily/,
                                       #   dev_spend.json, audit_anchor.txt
```

### 17.2 Stack

At M0, Claude Code picks the newest release of each package that works with the others, locks it in `uv.lock`, and records notable versions in ADR 0002.

| Area | Choice |
| --- | --- |
| Language and tooling | Python 3.12; uv; ruff for lint and format; pyright (strict on `core`, `routing`, `cost`, `context`, `governance`); import-linter; pre-commit; detect-secrets |
| Server | FastAPI, uvicorn with uvloop and httptools, Jinja2, watchfiles |
| HTTP client | httpx with HTTP/2 |
| Data models and config | Pydantic v2, pydantic-settings, PyYAML, python-dotenv, python-ulid, zstandard, with JSON from the standard library (ADR 0030) |
| Storage | SQLAlchemy 2 (async) with aiosqlite, Alembic; asyncpg as an optional extra |
| Telemetry | prometheus-client, opentelemetry-sdk and the OTLP exporter, structlog |
| ML and numerics | numpy, scipy, scikit-learn, fastembed (ONNX Runtime), tokenizers, transformers (tokenizers and chat templates only, without torch), tiktoken |
| Evals | Hugging Face `datasets` and `huggingface_hub`, jsonschema, json-repair, sympy, pyarrow, duckdb, matplotlib, plotly |
| Benchmarks | hdrhistogram; nvidia-ml-py as the `gpu` extra |
| CLI | Typer, rich |
| Tests | pytest, pytest-asyncio, pytest-cov, pytest-socket, hypothesis, respx, syrupy |
| Optional extras | `train`: torch for `mlp` and `mf`, from PyTorch's CPU wheel index (pinned in `[tool.uv.sources]`) so no CUDA build is pulled; `gpu`: nvidia-ml-py; `postgres`: asyncpg |
| Outside the venv | vLLM in `.venv-vllm` or its official image; Docker; llama.cpp |

### 17.3 Conventions

- **Import layers**, enforced by import-linter contracts in `.importlinter`:
  - `core` imports nothing else from the package, and `telemetry` imports only `core`. Every runtime package may import `core` and `telemetry`.
  - `privacy`, `context`, `cost`, `local` and `reliability` import nothing else. `cache` may also import `context`, for embeddings; `providers` may also import `context`, for tokenizers.
  - `routing` may also import `context`, `cost`, `privacy` and `local`. Health, breaker and rate-limit state reach it through the decision snapshot (`core.snapshot`), which `execution` builds.
  - `governance` may also import `cost`.
  - `execution` may import every runtime package, and `api` and `cli` may import anything.
  - `evals`, `training`, `bench`, `sim` and `agentloop` may import runtime packages, and runtime packages never import them.
- **Types.** Pydantic models at I/O boundaries and in config; frozen, slotted dataclasses for hot-path internals.
- **Units.** IDs are ULIDs; times are UTC ISO-8601 with `Z`; money is integer nanodollars; tokens are ints; durations in code are seconds as floats, in storage milliseconds as ints.
- **Async.** All I/O is async, with no synchronous HTTP anywhere. CPU-heavy work runs in pools (§4.3).
- **Errors** are typed in `switchyard.core.errors`. Only the API layer maps them to HTTP.
- **Logs** use structlog with `noun.verb` event names, such as `request.completed` and `budget.overrun`.
- **Tests** mirror the package tree. Each package's `__init__.py` has a docstring stating its responsibility.
- **Git.** Commit messages follow Conventional Commits with the milestone as the scope, such as `feat(m1): <change>`, and finished milestones are tagged `m<n>` (ADR 0009).

### 17.4 Make targets

| Target | Does |
| --- | --- |
| `make setup` | `uv sync` (development dependencies, no optional extras), turn on the git hooks in `.githooks`, which run pre-commit (ADR 0010), create `var/` |
| `make fmt` | `ruff format` and `ruff check --fix` |
| `make lint` | ruff check, ruff format check, import-linter, detect-secrets |
| `make type` | pyright |
| `make test` | pytest on `tests/unit`, `tests/property`, `tests/contract` and `tests/integration`, excluding the `gpu`, `paid`, `docker`, `llamacpp`, `slow` and `flaky_quarantine` markers, with coverage gates (§20.9) |
| `make test-all` | Every test directory and marker the machine can run, starting the fake servers that conformance tests need; markers whose requirements are missing skip with a reason |
| `make check` | lint, type, test |
| `make serve` | `switchyard serve --config config/switchyard.yaml` |
| `make smoke` | Start two fake servers and the gateway with `tests/fixtures/smoke.yaml`, run the SDK conformance suite (§20.4), stop everything |
| `make bench-overhead` | E1 against the fake upstream |
| `make eval-smoke` | The smoke suite against fake models, with a report |
| `make reproduce` | Re-run every published experiment this machine can run, from each result's `manifest.json`, and compare the new summaries with `docs/results/` |
| `make clean` | Remove caches and build files, never `var/` or `results/` |

### 17.5 CI

- `ci.yml`, on every push and pull request: Ubuntu, Python 3.12, uv cache, then `make check` and `make smoke`, and the tests that `make check` runs include the README regeneration check (§15.2) and the smoke eval on the fakes that `make eval-smoke` runs. Nothing in CI uses secrets, a GPU, Docker or paid APIs.
- `nightly.yml`: the `slow` and quarantined tests, among them the simulator's acceptance test, `pip-audit`, and a short overhead benchmark, E1 at a concurrency of 16 only, which measures the last release beside the current commit and fails when the overhead grew by more than 20% (§12.9, ADR 0021). Each of the three runs whatever the others found, and the run fails when any of them does. When the overhead check fails, the runs that it compared are kept for 7 days.

### 17.6 Templates

`CLAUDE.md`, created in M0 and kept short:

```markdown
# Switchyard
Cost- and quality-aware LLM gateway. Source of truth: docs/DESIGN.md. Progress: PROGRESS.md.

## Commands
make setup | make check | make smoke | make serve | uv run switchyard --help

## Rules (full text: docs/DESIGN.md section 0.3)
- No paid API calls unless SWITCHYARD_ALLOW_PAID=1 and SWITCHYARD_DEV_BUDGET_USD > 0.
- No accounts, provisioning, push, publish, sudo or global installs. No secrets in git.
- Model-written code runs only in the Docker sandbox. Never trust_remote_code. Never invent results.

## Working
- Start: git status, read PROGRESS.md, make check. One task per commit: "M<n>: ...". Never commit red.
- Before stopping: update PROGRESS.md with the exact next step.
```

`PROGRESS.md` is one page with these sections, in order: What is done; What comes next (the task and its exact next step); What waits on the owner (the H-item and what is needed); The milestones (a table with one line for each, with what it gave us and the day of its tag). `docs/history.md` is the long record behind it: what each milestone did; what waited on a person; measured results (links to `docs/results`); downloads (model, revision, size); known issues.

`.claude/settings.json`, so routine commands run without prompts (check the rule syntax against the current [Claude Code settings docs](https://code.claude.com/docs/en/settings)):

```json
{
  "permissions": {
    "allow": [
      "Bash(uv run *)", "Bash(uv sync *)", "Bash(uv add *)", "Bash(make *)",
      "Bash(git status)", "Bash(git diff *)", "Bash(git add *)", "Bash(git commit *)",
      "Bash(git log *)", "Bash(git tag *)", "Bash(docker run *)", "Bash(docker ps *)"
    ],
    "deny": ["Bash(git push *)", "Bash(sudo *)", "Read(./.env)"]
  }
}
```

The committed file keeps only the `sudo` and `.env` denials. The allow list is left for the human to add, because Claude Code does not widen its own permissions, and the push denial is dropped because the owner asked for every commit to be pushed (ADR 0011).

### 17.7 CLI reference

| Command | Purpose |
| --- | --- |
| `switchyard serve` | Run the gateway |
| `switchyard config validate`, `show`, `schema` | Validate config, print it with secrets masked, print its JSON Schema |
| `switchyard catalog check` | Compare the catalog with each provider's own list of models (§8.2) |
| `switchyard db migrate` | Apply Alembic migrations |
| `switchyard keys create`, `list`, `revoke` | Manage client and admin keys |
| `switchyard explain <request_id>` | Explain one decision (§7.10) |
| `switchyard fake-backend` | Run a fake OpenAI-compatible backend (§10.7) |
| `switchyard fleet up`, `down`, `status`, `plan` | Run local backends; plan VRAM (§9.7, §10.3) |
| `switchyard eval run`, `report` | Matrix evals and their reports (§14.3) |
| `switchyard dataset build` | Build a suite from captured traffic (§14.1) |
| `switchyard label` | Human labeling (§14.10) |
| `switchyard router train`, `eval` | Train and evaluate quality predictors (§7.5, §14.7) |
| `switchyard policy list`, `preview`, `shadow`, `canary`, `promote`, `rollback` | Policy lifecycle (§11.6) |
| `switchyard approvals list`, `approve`, `deny` | Approvals (§11.3) |
| `switchyard budget list`, `set` | Budgets (§11.1) |
| `switchyard ledger export` | Parquet export (§13.7) |
| `switchyard audit verify` | Check the audit chain (§11.7) |
| `switchyard bench gateway`, `serving`, `energy`, `breakeven` | Benchmarks (§15) |
| `switchyard sim run` | Simulator scenarios (M13) |
| `switchyard agentloop run` | AgentLoop suite (§14.1.1) |
| `switchyard report <run_id>`, `report publish`, `report readme` | Reports and results provenance (§15.2) |
| `switchyard data purge` | Delete stored data for an app (§16.3) |
| `switchyard version` | Versions of Switchyard and key dependencies |
| `switchyard eval synth` | Generate synthetic suites (§14.11) |
| `switchyard router bootstrap` | Synthetic suites, budgeted matrix, training, gates and promotion in one resumable run (§14.11) |
| `switchyard config init` | Write `config/switchyard.yaml` for this machine from the keys and backends it finds (§0.8) |

## 18. Configuration reference

One YAML file holds deployment choices and one catalog file holds facts about models; both are validated at startup and on every hot reload, and the committed example (§18.3) MUST load in a test with only fake models enabled.

### 18.1 Files, precedence and validation

- `config/switchyard.yaml` holds deployment choices: providers, enabled models, apps, policies, budgets and limits. `config/switchyard.example.yaml` is the committed, complete example.
- `catalog/models.yaml` holds facts per model, each with `as_of` and `source`: prices and cache rules (§8.2), capabilities (§6.2), context window, tokenizer, provider family, quality and latency priors, and a `data_policy` note. Config may override a catalog field for one deployment, such as a local model's context window, which is whatever `max_model_len` was chosen.
- **Precedence**, lowest first: code defaults, the YAML file, environment overrides named `SWITCHYARD__<SECTION>__<KEY>` (pydantic-settings with `__` as the nesting delimiter), then CLI flags such as `serve --port`.
- **Interpolation:** `${env:NAME}`, or `${env:NAME:-default}`. A missing variable is an error naming the key, unless its provider has `enabled: false`.
- `apps.default` supplies defaults for every other app; an app sets only what differs.
- **Validation** is the Pydantic schema plus semantic checks: every referenced model, provider, policy and budget exists; enabled paid models have prices; required capabilities are known; router artifacts load; virtual models map to existing policies; remote binding follows §16.7. A reference to a disabled model or provider is a warning, not an error: a disabled model is never a candidate, but its catalog priors still serve as a reference floor (§7.6), so the example loads with only the fakes enabled. `switchyard config schema` prints the JSON Schema, and `switchyard config validate` runs every check.
- **Hot reload** is described in §12.10.

### 18.2 Environment variables

| Variable | Purpose |
| --- | --- |
| `SWITCHYARD_CONFIG` | Config path; default `config/switchyard.yaml` |
| `SWITCHYARD_DATA_DIR` | Runtime data directory; default `var` |
| `SWITCHYARD_LOG_LEVEL` | Log level; default `info` |
| `SWITCHYARD_ALLOW_PAID` | Must be `1` for any paid API call (§0.3) |
| `SWITCHYARD_DEV_BUDGET_USD` | Development spend cap for evals and tests; 0 or unset blocks paid calls |
| `SWITCHYARD_KEY_PEPPER` | HMAC pepper for stored key hashes (§5.5), and the secret behind the hashes that a role is known by (§7.2), so a new one makes the gateway learn its roles anew; required, and `make setup` writes a random one to `.env` when it is missing |
| `SWITCHYARD_APPROVAL_WEBHOOK` | Notification URL for approvals and alerts (§11.3) |
| `SWITCHYARD_WEBHOOK_SECRET` | HMAC secret for webhook signatures |
| `SWITCHYARD_METRICS_TOKEN` | Bearer token for `/metrics` when remote |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` | Provider keys (H2) |
| `VLLM_API_KEY` | Shared secret between Switchyard and local vLLM |
| `HF_TOKEN` | Optional, for Hugging Face rate limits only; gated models are not used |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Standard OpenTelemetry exporter endpoint |

Client programs set their own variable holding a `syk_` key; it is not read by the server.

### 18.3 Complete example

Dollar amounts, watts and electricity prices below are placeholders for the human to set, not facts.

```yaml
version: 1
seed: 1234

server: {host: 127.0.0.1, port: 8088, allow_remote: false, behind_tls_proxy: false}
auth: {mode: keys}                       # keys | none (none only on loopback)
storage:
  db_url: sqlite+aiosqlite:///var/switchyard.db
  retention_days: {requests: 180, payloads: 30}

telemetry:
  metrics: {enabled: true, bearer_token: "${env:SWITCHYARD_METRICS_TOKEN:-}"}
  tracing: {enabled: false, otlp_endpoint: "${env:OTEL_EXPORTER_OTLP_ENDPOINT:-}", sample_ratio: 1.0}
  capture_content: false
  logging: {level: info, content: false, file: var/logs/switchyard.log}

catalog: catalog/models.yaml

providers:
  - id: fake-local                       # plays a local GPU backend (§10.7)
    kind: fake
    profile_file: tests/fixtures/fake_profiles/default.yaml
    local: true
    payment: {mode: owned, active_watts: 300, idle_watts: 50, usd_per_kwh: 0.30, fixed_usd_per_hour: 0.10}
  - id: fake-api                         # plays a paid API, priced from the catalog
    kind: fake
    profile_file: tests/fixtures/fake_profiles/default.yaml
    local: false
    rate_limits: {rpm: 600, tpm: 2000000}
    simulate_paid: false                 # true: the spend guard treats it as paid (§14.3)
  - id: vllm-main
    kind: openai_compat
    profile: vllm
    enabled: false                       # turn on after H3
    base_url: http://127.0.0.1:8001/v1
    api_key: "${env:VLLM_API_KEY:-}"
    local: true
    gpu_ids: [0]
    metrics_url: http://127.0.0.1:8001/metrics
    max_inflight: 96
    max_queue: 64
    payment: {mode: owned, active_watts: 350, idle_watts: 60, usd_per_kwh: 0.35, fixed_usd_per_hour: 0.25}
  - id: anthropic
    kind: anthropic
    enabled: false                       # turn on after H2
    base_url: https://api.anthropic.com
    api_key: "${env:ANTHROPIC_API_KEY}"
    rate_limits: {rpm: 50, tpm: 200000}
  - id: openai
    kind: openai_responses               # its GPT-6 models need it for tools (ADR 0028)
    enabled: false
    base_url: https://api.openai.com/v1
    api_key: "${env:OPENAI_API_KEY}"
  - id: openrouter
    kind: openai_compat
    profile: openrouter
    enabled: false
    base_url: https://openrouter.ai/api/v1
    api_key: "${env:OPENROUTER_API_KEY}"

models:                                  # catalog entries enabled here, bound to providers
  - {id: fake/small, provider: fake-local}
  - {id: fake/large, provider: fake-api}
  - {id: local/gpt-oss-20b, provider: vllm-main, upstream: gpt-oss-20b, enabled: false, overrides: {context_window: 32768}}
  - {id: anthropic/claude-haiku-5-5, provider: anthropic, enabled: false}
  - {id: anthropic/claude-sonnet-5-5, provider: anthropic, enabled: false}

apps:
  default:
    policy: economy                      # the cheapest model that meets the floor (§7.6)
    quality_floor: 0.85
    floor_strict: false
    reference_model: null                # null: the cheapest model that is likely before any labels (§7.6)
    quality_margin: 0.02
    max_cost_usd: 0.25
    latency_slo_ms: 20000
    sensitivity: internal
    allowed_providers: [fake-local, fake-api, vllm-main, anthropic, openai, openrouter]
    pii_action: upgrade                  # upgrade | off
    allow_context_transform: false
    reasoning_required: false            # true: never drop requested reasoning (§7.4)
    cascade: auto
    cascade_streaming: skip              # skip | buffer
    cache: {exact: true, semantic: false}
    store_content: full                  # full | redacted | none
    payload_retention_days: 30
    publishable: false
    capture: false
    default_max_output_tokens: 4096
    default_max_output_tokens_reasoning: 32768
    on_no_feasible: error                # error | relax_cost_cap | relax_latency
    switch_margin: 0.01
    kappa_consistency: 0.0
    explore: false                       # true: try cheaper models on some sessions (§7.9)
    hedge: {enabled: false}
    priority: normal
    limits: {rpm: 120, tpm: 400000, concurrent: 32}
    escalation: {enabled: false, model: null, tool_errors: 2, invalid_calls: 1, repeated_calls: 2, retries: 2, expected_steps: 20, steps_factor: 2.0, finish_check: null, hold_steps: null}   # §7.11, where finish_check takes {model, rubric, effort, max_output_tokens}
    budgets: [global-month]
  trading:
    capture: true
    budgets: [global-month, trading-month]
    aliases:
      claude-sonnet-5-5: {target: switchyard/auto, reference_model: anthropic/claude-sonnet-5-5}
  lha:
    allow_context_transform: true
    explore: true
    exploration: {epsilon: 0.10, max_failures: 2}   # a tenth of sessions, and two failures end a trial
  eval:
    cache: {exact: false, semantic: false}
    budgets: [dev-eval]

policies:                                # switchyard/economy, /quality and /private map to the same-named policies
  balanced:
    type: utility
    predictor: live                      # the router the bootstrap promoted, or the prior until one is
    lambda: {init: 40.0, min: 1.0, max: 5000.0}
    mu: 0.5
    z: 1.0
  economy: {type: economy, predictor: live}
  quality: {type: quality, predictor: live}
  private: {type: utility, predictor: live, local_only: true}
  extract-cascade:
    type: cascade
    steps:
      - {model: fake/small, verifiers: [schema, logprob], threshold: 0.8}
      - {model: fake/large}

router:
  embedder: {model: BAAI/bge-small-en-v1.5, threads: 2, micro_batch: {max_items: 16, max_wait_ms: 2}}
  artifacts_dir: artifacts/routers
  task_classifier: tasks@live
  prior: {count: session, family_min: 1, family_certainty: own, max_labels: 30, max_age_days: 90}   # old labels fade (§7.5)
  serving: {proof: own, start: 0.80, below_reference: 0.06}   # who serves under a quality floor (§7.6)
  knn: {k: 32, temperature: 0.05, kappa: 4, ood_similarity: 0.6}

context:
  safety_margin: {ratio: 0.02, tokens: 64}
  keep_recent_turns: 2
  pin_first_user: true
  transformed_quality_penalty: 0.05
  compaction: {compact_at: 0.6, chunk_tokens: 8192, summary_tokens: 512, compactor_model: fake/small}

sessions: {implicit_ttl_s: 1800, explicit_ttl_s: 86400, max_in_memory: 10000, inherit_lease_in_session: false}

cache:
  exact: {ttl_s: 86400, max_mb: 512}
  semantic: {ttl_s: 21600, threshold: 0.97}

pacing: {interval_s: 60, eta: 0.5, soft_lambda_multiplier: 1.5}

budgets:
  - {id: global-month, scope: global, period: month, limit_usd: 60, soft_limit_pct: 80, on_soft: raise_lambda, on_hard: local_only, count_local: false, count_synthetic: false, timezone: America/Los_Angeles}
  - {id: trading-month, scope: "app:trading", period: month, limit_usd: 30, on_hard: require_approval}
  - {id: dev-eval, scope: "app:eval", period: month, limit_usd: 10, on_hard: block}

approvals:
  default_mode: fail_fast
  hold_max_s: 120
  expiry_s: 3600
  include_preview: false
  rules:
    - {name: expensive-request, when: {estimated_cost_usd_gt: 0.50}, action: require_approval}
    - {name: big-lease, when: {lease_max_usd_gt: 5.00}, action: require_approval}
  notify: {webhook_url: "${env:SWITCHYARD_APPROVAL_WEBHOOK:-}", format: ntfy, hmac_secret: "${env:SWITCHYARD_WEBHOOK_SECRET:-}"}

leases: {max_ttl_s: 86400, default_on_exhausted: local_only}

reliability:
  timeouts:
    local: {connect_s: 2, ttft_s: 30, idle_s: 30, attempt_s: 600}
    api: {connect_s: 5, ttft_s: 60, ttft_reasoning_s: 300, idle_s: 60, attempt_s: 600}
  retries: {max_same_backend: 2, base_ms: 200, cap_ms: 5000, budget_ratio: 0.10}
  breaker: {window_s: 60, window_calls: 50, failure_rate: 0.5, min_calls: 10, consecutive: 5, open_s: 30, max_open_s: 300}
  admission: {global_max_inflight: 512, shed_loop_lag_ms: 200}
  limits: {max_body_mb: 20, max_messages: 2000, max_tools: 256, max_message_mb: 2}
  loop_guard: {repeat_count: 5, window_s: 60, max_turns_per_session: 200, max_requests_per_minute: 60}

local:
  scrape_interval_s: 1
  health_interval_s: 5
  congestion_price: {pi0: 0.0}
  residency: {enabled: false, window_s: 600, max_drain_s: 30}
  capacity: {enabled: false, mode: manual, idle_minutes: 20}

evals:
  results_dir: results
  response_cache: results/cache/responses.sqlite
  judge: {model: fake/large, rubric_version: v1, local_model_for_private: fake/small}
  judge_audit_rate: 0.02
  judge_audit_daily_usd: 0.50
  bootstrap: {max_usd: 25, items_per_family: 500, pilot_items: 50}

lifecycle: {promotion: auto}            # auto | manual (§11.6)
```

### 18.4 Where each section is explained

| Section | Explained in |
| --- | --- |
| `server`, `auth` | §5.5, §16.7 |
| `storage`, `telemetry` | §13 |
| `catalog`, `models` | §6.2, §8.2, §10.2 |
| `providers` | §6.6, §10.1, §8.4 (`payment`) |
| `apps` | §5.3, §7, §9, §11, §12, §16.3 |
| `policies`, `router` | §7.5–§7.9 |
| `context`, `sessions`, `cache` | §9 |
| `pacing`, `budgets`, `approvals`, `leases` | §8.6, §11 |
| `reliability` | §12 |
| `local` | §8.4, §10 |
| `evals` | §14 |
| `lifecycle` | §11.6 |

## 19. Milestone plan

Work runs in order from M0 to M43, where M19 to M26, added on 2026-12-11, turn the finished build into one that a reviewer finds convincing, with paid calls in those eight capped at 15 dollars for the round, M27 to M30, added on 2026-12-14, check that routing changes nothing it should not, move a struggling agent session to a stronger model, ready the specialist of M17 for the GPU and polish the release, with paid calls in those four capped at 25 dollars, M31 to M34, added on 2026-12-23, ask whether routing beats one good mid-priced model and bring the catalog up to date, with paid calls capped at 25 dollars for the four and at 7, 9 and 4 dollars for M31, M32 and M33, while M34 spends nothing, M35 to M38, added on 2026-12-26, let a new install learn from its own traffic which model each role needs, ask on a public benchmark whether routing still wins, learn how fast each model is from the ledger and make the release that says so, with paid calls capped at 25 dollars for the four, which is 9 for M35, 16 for M36 and nothing for the other two, all through the spend guard, M39, added on 2026-12-27, mends the rule by which a new install serves its models, without a paid call, M40 to M42, added on 2027-01-01, let old labels fade, test the rule live once and make the docs readable for a newcomer, with paid calls in M41 alone, which are capped at 8 dollars, and M43, added on 2027-01-02, lets the router know a role again when its prompt changes, without a paid call, and comes before the release that ends M42. Each milestone is shippable on its own, runs without keys or a GPU unless it says otherwise, and ends with the acceptance checks below plus the definition of done (§0.6).

Four gates mark the points worth showing to someone: Gate 1 after M2 (drop-in compatible), Gate 2 after M7 (a learned router beats baselines offline), Gate 3 after M11 (reproducible serving benchmarks) and Gate 4 after M16 (the first headline result on real agent work).

```mermaid
flowchart TB
  subgraph P1["Phase 1: Foundations"]
    M0["M0 Bootstrap"] --> M1["M1 Gateway, fakes"] --> M2["M2 Adapters, formats"]
  end
  M2 --> G1{{"Gate 1: drop-in, both SDKs pass the conformance suite"}}
  G1 --> M3
  subgraph P2["Phase 2: Routing intelligence"]
    M3["M3 Reliability"] --> M4["M4 Tokens and cost"] --> M5["M5 Routing engine"] --> M6["M6 Eval harness"] --> M7["M7 Learned routers"]
  end
  M7 --> G2{{"Gate 2: a learned router beats every baseline offline"}}
  G2 --> M8
  subgraph P3["Phase 3: Efficiency"]
    M8["M8 Cascades"] --> M9["M9 Context, memory"] --> M10["M10 Local fleet"] --> M11["M11 Benchmarks"]
  end
  M11 --> G3{{"Gate 3: serving benchmarks reproduce from their manifests"}}
  G3 --> M12
  subgraph P4["Phase 4: Operations and agents"]
    M12["M12 Governance"] --> M13["M13 Simulator"] --> M14["M14 Observability, UI"] --> M15["M15 Online learning"] --> M16["M16 Agent workloads"]
  end
  M16 --> G4{{"Gate 4: the first headline result on real agent work"}}
  G4 --> M17
  subgraph P5["Phase 5: Finish"]
    M17["M17 Specialist LoRA (optional)"] -.-> M18["M18 Write-up"]
  end
  M18 --> M19
  subgraph P6["Phase 6: Convincing"]
    M19["M19 Green baseline"] --> M20["M20 Front door"] --> M21["M21 Study guide"] --> M22["M22 Hard AgentLoop"]
    M22 --> M23["M23 Outcome-scored agents"] --> M24["M24 Overhead under load"] --> M25["M25 Router and judge"] --> M26["M26 GPU runbook"]
  end
  M26 --> M27
  subgraph P7["Phase 7: Release"]
    M27["M27 Routing parity"] --> M28["M28 Session escalation"] --> M29["M29 Specialist code"] --> M30["M30 Release"]
  end
  M30 --> M31
  subgraph P8["Phase 8: Against one good model"]
    M31["M31 Every model alone"] --> M32["M32 Learning from outcomes"] --> M33["M33 Finish check"] --> M34["M34 Catalog, release"]
  end
  M34 --> M35
  subgraph P9["Phase 9: On its own traffic"]
    M35["M35 A new install learns"] --> M36["M36 Public benchmark"] --> M37["M37 Learned latency"] --> M38["M38 README, release"]
  end
  M38 --> M39
  subgraph P10["Phase 10: After the review of v1.2.0"]
    M39["M39 A rule that does not overspend"]
  end
  M39 --> M40
  subgraph P11["Phase 11: After the review of v1.2.1"]
    M40["M40 Old labels fade"] --> M41["M41 One live test"] --> M43["M43 Roles whose prompts change"] --> M42["M42 Docs, release"]
  end
```

Phases run strictly in order. Each gate is a point to stop, take stock and show the work.

### M0. Bootstrap

Goal: an empty repo that is green and fully tooled.

- [ ] Create `.gitignore` (covering `var/`, `results/`, `artifacts/`, `datasets/personal/`, `config/switchyard.yaml`, `.env`, `.venv*`), an Apache-2.0 `LICENSE`, and a README stub.
- [ ] Write `pyproject.toml` with the src layout, the `switchyard` console script and the extras (§17.2), then lock with uv.
- [ ] Configure ruff, pyright, pytest (markers from §20.1, pytest-socket on by default), import-linter contracts (§17.3), and pre-commit with ruff and detect-secrets plus its baseline.
- [ ] Add the Makefile (§17.4), both CI workflows (§17.5), `CLAUDE.md`, `PROGRESS.md` and `.claude/settings.json` (§17.6), `.env.example`, `docs/DESIGN_CHANGELOG.md`, the ADR template and ADRs 0001–0008 (§21.2).
- [ ] Create every package with a docstring, plus `core.clock`, `core.rng`, `core.ids` and `core.errors`, and `switchyard version`.

Acceptance: `make setup && make check` passes on a clean clone; `uv run switchyard version` prints versions; `uv run lint-imports` passes.

### M1. Gateway skeleton with fakes

Goal: an OpenAI-compatible endpoint serving fake models, streaming and not, with a ledger and metrics.

- [ ] Canonical types and validators (§6.1).
- [ ] Config and catalog loaders, with `${env:...}` interpolation (§18.1), and `catalog/models.yaml` holding the two `source: synthetic` fake entries (§8.2).
- [ ] Fake provider, in-process and as a server, with planted skills, the load model and `time_scale` (§10.7).
- [ ] `/v1/chat/completions` with the pinned-model path, SSE encoding and the `openai_compat` adapter, tested against the fake server.
- [ ] `/v1/models`, `/healthz`, `/readyz` and `/metrics`.
- [ ] Keys: `switchyard keys create`, HMAC storage and both auth headers (§5.5); `auth.mode: none` on loopback only.
- [ ] Ledger tables `requests`, `attempts`, `payloads` and `api_keys` with the first Alembic migration and the batched writer (§13.1).
- [ ] Request IDs and the `x-switchyard-request-id` and `x-switchyard-model` headers; structlog with the redaction processor.
- [ ] `switchyard serve` and `switchyard fake-backend`.

Acceptance: the OpenAI-SDK half of the conformance suite (§20.4) passes against fakes (non-streaming, streaming with usage, tools, JSON schema); every test request leaves a ledger row with usage and timings; `/metrics` shows `switchyard_requests_total`; `make smoke` passes for the OpenAI half (the Anthropic half arrives in M2); unit tests cover validators, interpolation, key hashing and redaction.

### M2. Provider adapters and translation

Goal: both formats in both directions through the canonical model. Gate 1.

- [ ] `/v1/messages` with Anthropic SSE events, and `/v1/messages/count_tokens`.
- [ ] The native Anthropic adapter, and the `openai_compat` profiles (§6.6).
- [ ] Translation rules (§6.3): tool-ID maps, reasoning parts, JSON through tool emulation, and `LOSSY.md`.
- [ ] Usage and error normalization with per-provider pattern tables (§6.4, §6.5).
- [ ] Contract fixtures written by hand from the official API references; recorded fixtures only after H2, through the spend guard.
- [ ] Check §6.3–§6.4 against current API references and record any corrections in the changelog.
- [ ] Stretch: a minimal non-streaming `/v1/responses` inbound route.

Acceptance: round-trip property tests run 500 or more examples per format; the Anthropic adapter passes contract tests against mocked responses (respx); the full conformance suite passes for both SDKs against fakes.

### M3. Reliability

Goal: failures handled by class, under one deadline.

- [ ] Deadlines and timeouts (§12.1); retries with full jitter and the retry budget (§12.2).
- [ ] Circuit breakers and the health prober (§12.3); rate limiters adapting to provider headers (§12.4).
- [ ] Admission control, size limits and load shedding (§12.5); streaming failure semantics (§12.7); loop guard (§12.8); hedging behind its flag (§12.6).
- [ ] Fault injection in the fakes: error rates, 429 with `Retry-After`, slow TTFT and mid-stream drops.

Acceptance: with 30% upstream errors, every request succeeds through retries or fallbacks within its deadline; breaker transitions are asserted with the injected clock; a mid-stream drop after the first byte produces the right error event in both formats, and a drop before it falls back transparently; a fake runaway agent gets 403 `loop_detected` after 5 repeats; passing the global cap returns 503 with `Retry-After`.

### M4. Tokens and cost

Goal: exact or calibrated token counts, and correct money.

- [ ] Tokenizer registry with Hugging Face tokenizers and chat templates (tokenizer files only), tiktoken, heuristics and EWMA calibration (§9.1).
- [ ] `catalog/models.yaml` for every configured model, with prices and cache rules from official pages, recording `source` and `as_of`, and null where a page cannot be read (§8.2).
- [ ] The cost engine in nanodollars (§8.3, §8.4), cost columns and a migration, cache savings and allocation (§8.7), and an OpenRouter reconciliation stub, which M39 took out again.
- [ ] `x-switchyard-cost-usd` and `GET /v1/requests/{id}`.

Acceptance: known-answer tests match hand-computed costs, including 1.25× and 2× writes, read multipliers and tiers; property tests show cost is non-negative, monotone in each token count, and never higher with cache hits; local token counts equal `apply_chat_template` plus tokenization (and vLLM `/tokenize` once H3 is done); config validation fails when an enabled paid model has no price.

### M5. Routing engine v1

Goal: explainable routing on priors, with every constraint and policy.

- [ ] Features (§7.2), with the fastembed embedder on a thread pool, micro-batching and an LRU cache.
- [ ] Task classifier v0: rules, plus logistic regression trained on public prompts mapped to tasks (§7.3).
- [ ] Constraints with reason codes (§7.4); the prior predictor (§7.5); the `fixed`, `rules`, `utility`, `economy` and `quality` policies (§7.6).
- [ ] Virtual models and aliases (§5.2); routing controls and their precedence (§5.3).
- [ ] Decision traces, the `decisions` table, response headers, `include_trace`, `dry_run` and `switchyard explain` (§5.4, §7.10); state snapshots and seeded RNG.

Acceptance: each constraint code removes a candidate exactly when it should; utility picks the expected model across λ values, respects floors on the lower bound and breaks ties deterministically; snapshot tests cover `explain` output; replaying the same request and snapshot gives the same trace hash; decision time p99 is 10 ms or less, embedding excluded, at 64 concurrent requests.

### M6. Eval harness v1

Goal: a matrix of answers and scores for every suite and model, at no cost on fakes.

- [ ] Suite registry and loaders for `smoke`, `gsm8k`, `math500`, `mmlu_pro`, `ifeval`, `humaneval_plus`, `mbpp_plus`, `bfcl`, `arena_hard`, `extract_synth` and `routerbench`, with dataset cards (§14.1, §14.2).
- [ ] The matrix runner with response cache, resume, spend guard and `var/dev_spend.json` (§14.3).
- [ ] Scorers (§14.4), with the Docker sandbox for `code_tests` (§16.4), skipped with a reason when Docker is missing.
- [ ] The judge with position swapping and versioned rubrics (§14.5); statistics (§14.6); Markdown, HTML and PNG reports.
- [ ] `switchyard eval run`, `switchyard eval report` and `make eval-smoke`.

Acceptance: `make eval-smoke` reports fake accuracies whose intervals contain the planted skills; statistics tests match reference values; paid calls are refused without both flags and stop at the cap with them (using a fake provider with `simulate_paid: true`); the RouterBench loader yields a matrix of 30,000 or more items across 11 models, or skips with a reason.

### M7. Learned routers and offline evaluation

Goal: routers that learn, measured offline. Gate 2.

- [ ] The `knn`, `logreg`, `mlp` and `mf` predictors with calibration (§7.5), with the `train` extra installed by `uv sync --extra train`; the output-length model (§8.5).
- [ ] `switchyard router train` with artifacts and manifests (§11.5); `switchyard router eval` with curves, APGR and CPT, cost at quality, ECE, regret, oracle and baselines (§14.7).
- [ ] Tuned thresholds for the `ladder` policy; task classifier retrained on more data.
- [ ] Synthetic workload generators and `switchyard router bootstrap` (§14.11), run end to end on fakes.

Acceptance: routers trained on the fake matrix send `extract` to `fake/small` and `reason` to `fake/large`, with APGR above 0.8 on held-out fake data; on RouterBench, every learned router beats random routing's expected curve with intervals; ECE on fake data is 0.05 or less after calibration; `switchyard router bootstrap` on fakes recovers the planted skill table and promotes the result, and no template appears in both the training and the test split.

### M8. Cascades and verifiers

Goal: try cheap, verify, escalate.

- [ ] The cascade policy and executor with buffered streaming and per-step reservations (§7.7, §11.2).
- [ ] Verifiers: `schema`, `tool_call`, `logprob` with calibration, `self_consistency`, `verifier_model` and `unit_tests`; the score combiner; threshold tuning; re-deciding after a failed step; expected cascade cost.

Acceptance: offline on the fake matrix, the cascade costs less than always-large with quality within 1 point; online with fakes, a schema failure escalates, a budget cut returns the best answer with `x-switchyard-degraded: budget_cascade_cut`, streaming requests skip cascades by default, and `buffer` mode replays SSE.

### M9. Context and memory

Goal: fit any window, keep caches warm, cache safely.

- [ ] The context fitter (§9.2) and compaction checkpoints with pre-compaction (§9.3).
- [ ] Session state and cache-aware stickiness, with p\_hit learning (§7.8, §9.5).
- [ ] Cache plans: Anthropic breakpoints or automatic caching with the TTL rule, OpenAI `prompt_cache_key` partitioning, and stable serialization (§9.4).
- [ ] Exact and semantic caches with guards (§9.6); the E10 pair set, generated from templates by swapping numbers, tickers, dates and negations.

Acceptance: fitter invariants hold on 1,000 or more generated conversations; over 20 turns, the prefix up to the last checkpoint is byte-identical between consecutive requests; a session stays on its model unless the utility gain beats the switch cost, and moves when another model becomes far cheaper; with guards on, the near-miss set produces no false hits; cache-write rule tests reproduce the 0.28 and 1.11 thresholds.

### M10. Local fleet

Goal: local backends observed closely enough to route around their queues. Needs H3 for real GPUs.

- [ ] Backend registry and payment modes; the metrics scraper and its name map (§10.4); the latency predictor (§10.5); replica scoring (§10.6).
- [ ] The VRAM planner with Hub fetches of `config.json` and the safetensors index (§9.7).
- [ ] The vLLM launcher and profiles with flag validation (§10.3); the residency manager (§10.8); the capacity-control scaffold (§10.9); the llama.cpp profile.
- [ ] Model selection per §10.2, recorded in an ADR.

Acceptance: against the fake server, the scraper reads vLLM-named metrics, the latency predictor is within 20% of simulated latency across load levels, and traffic spills over when the queue would break the latency target; planner unit tests match hand calculations on config fixtures; fake sleep and wake transitions drain without losing a request; once llama.cpp is installed (H4), a llama.cpp request on `cpu-dev` succeeds end to end, and until then that test skips with a reason. With H3: a real vLLM request with tools and a JSON schema succeeds, and the planner's error against vLLM's log is recorded.

### M11. Serving and efficiency benchmarks

Goal: E1–E4 and E9 as reproducible pipelines. Gate 3.

- [ ] The load generator: open-loop Poisson, trace replay and closed-loop, recording into HdrHistogram (§15.1).
- [ ] E1 with py-spy flame graphs; serving orchestration around `vllm bench serve` and the load generator; NVML energy; $/M tokens and joules per token.
- [ ] E2, E3 (through the eval harness), E4, and E9 (hosted equivalents through OpenRouter after H2).
- [ ] `switchyard report publish` and `switchyard report readme` (§15.2).

Acceptance: E1 runs on the development machine and is published with its hardware labeled; without a GPU, the E2–E4 pipelines pass a dry run against the fake server and say “not measured yet”; with H3, E2–E4 write full manifests and summaries.

### M12. Governance

Goal: spending that is safe to delegate.

- [ ] Budgets, periods and time zones (§11.1); reservations with ordered locks, synchronous events and crash recovery (§11.2); the pacing controller (§8.6).
- [ ] Approvals: rules, states, modes, standing approvals, notifications, CLI and admin API (§11.3). Leases and their API (§11.4).
- [ ] The version registry and `policy preview`, `shadow`, `canary`, `promote` and `rollback` with gate checks (§11.5, §11.6).
- [ ] The audit hash chain, `audit verify` and the daily anchor (§11.7).

Acceptance: across 100 seeds, 200 concurrent fake requests against a budget that fits 50 never exceed it and never deadlock; after a simulated crash, open reservations settle at their reserved amounts; `fail_fast`, `hold`, `degrade` and expiry each behave as specified, and a changed request fingerprint is rejected; leases exhaust and summarize correctly; promotion refuses without gate reports and approval; rollback is immediate; `audit verify` finds a tampered row.

### M13. Simulator and load-aware routing

Goal: E8 in simulation, testing pacing and spillover cheaply.

- [ ] A deterministic, heap-based discrete-event simulator running the real routing engine and pacing controller, with backend models from the latency predictor and fake profiles, and API latency and cost models.
- [ ] Workloads: Poisson, bursty, diurnal and replay from the ledger; scenarios in YAML; `switchyard sim run`.
- [ ] E8 in simulation, including the congestion-price ablation.

Acceptance: one simulated day of 50,000 requests runs in under 60 s; pacing stays within ±10% of target after one simulated day; under 2× load, spillover keeps interactive p95 TTFT within its target, or the published result says it does not.

### M14. Observability and admin UI

Goal: operate it without reading logs.

- [ ] The full metric set (§13.2); tracing through the `semconv` module (§13.3).
- [ ] Grafana dashboards and the compose stack with gateway, Prometheus, Grafana and Jaeger (§13.5).
- [ ] Admin pages with login, CSRF and CSP (§13.6); export, retention and the daily summary (§13.7).

Acceptance: an in-memory exporter test checks span names and attributes; UI tests cover login, CSRF rejection, approving from the inbox and rendering a decision; every metric a dashboard references exists in the registry; `docker compose -f deploy/compose.yaml config` validates where Docker exists.

### M15. Online learning and experimentation

Goal: learn from production safely.

- [ ] Feedback and implicit signals (§5.8); budgeted judge audits; replay with stored embeddings (§14.8).
- [ ] Exploration with exact propensities (§7.9); IPS, SNIPS and doubly robust estimators; the `lin_ts` bandit with nightly updates.
- [ ] Drift detection; the nightly job that drafts promotions.

Acceptance: on synthetic logged data with known policy values, estimator intervals cover the truth in at least 90% of 200 seeds; in the simulator, the bandit's regret over 50,000 requests is below ε-greedy's; a shifted task mix raises a drift alert.

### M16. Agent workloads

Goal: E6 and E7 on agent work. Gate 4.

- [ ] The AgentLoop world, tools, 40 tasks, graders, oracles and runner (§14.1.1).
- [ ] Capture mode and `dataset build` for personal apps (§14.1); `docs/integration.md` for the trading-agents and long-horizon-agents projects: base URL, aliases, session IDs, leases and feedback. Rollout to the trading agents follows a fixed order: capture first with every model pinned; then routing for low-risk roles such as summarization and extraction; the agent that makes trading decisions stays pinned until its personal suite passes the promotion gates (§14.9).
- [ ] E6 and E7, with lease run summaries.

Acceptance: all 40 oracles pass their graders in CI; AgentLoop runs end to end on fakes in CI and on real models after H2 or H3; after H6, personal suites exist and E6 and E7 are published as aggregates only.

### M17. Specialist LoRA (optional)

Goal: a cheaper local specialist for one high-volume prompt family, trained without API outputs. Needs H3.

- [ ] Sample N answers per item from the local model and keep only those that pass verifiers, programmatic gold answers or an open-weight judge (§16.6).
- [ ] Fine-tune a LoRA adapter on the kept answers, serve it with vLLM multi-LoRA, add it to the catalog as `local/<base>+<adapter>`, and run the matrix.
- [ ] Promote it through the lifecycle (§11.6).

Acceptance: the adapter beats its base model on the held-out family at equal cost, with intervals, and passes every gate.

M29 wrote this milestone's code, which `make gpu-all` runs after E9 as `switchyard bench specialist`, so its acceptance waits only on H3 (ADR 0039).

### M18. Write-up and polish

Goal: a repo a stranger can run in five minutes and a write-up an expert can check.

- [ ] README: the pitch, an architecture diagram, a five-minute quickstart on fakes, generated results tables and limitations.
- [ ] `docs/architecture.md`; curated `docs/results/`; `docs/writeup.md`, which leads with method and reports measured numbers with intervals, hardware and what did not work.
- [ ] `scripts/demo.sh` on fakes; `make reproduce` re-running every published experiment the machine can run; a final pass over ADRs and the changelog.
- [ ] The ready-to-use handoff (§0.8): `switchyard config init` first, so every provider with a key is enabled, then `switchyard router bootstrap` on every enabled model within its caps, then `docs/HANDOFF.md`.

Acceptance: a fresh clone runs `make setup && make smoke && make eval-smoke` on a laptop with no keys and no GPU; README numbers regenerate in CI; the write-up makes no claim without a linked result; on the build machine, `make serve` starts with the generated config and a bootstrapped or prior router live, and `docs/HANDOFF.md` lists what was measured and what still runs on priors.

### M19. Green baseline and CI health

Goal: `make check`, CI and the nightly job pass on any machine, so a reviewer's first run is green.

- [ ] Make `tests/unit/local/test_launcher.py::test_a_download_with_the_wrong_hash_is_removed` hermetic by faking the disk usage, since on a host with little free disk `fetch_gguf` refuses before it checks the hash, add a test of the free-space guard itself, and find every other test that depends on the host machine in the same way. Quarantine a test only with a written reason.
- [ ] Check the latest CI and nightly runs with `gh run list` and fix whatever is red.

Acceptance: `make check` passes on a fresh clone whatever the host's free disk; the latest CI and nightly runs are green; every quarantined test states its reason.

### M20. A front door for skimmers

Goal: a README a reviewer can skim in two minutes, with every number generated.

- [ ] Cut `README.md` to a short front page: a three-sentence pitch, a table of four or five headline numbers that the generator fills from saved summaries (gateway overhead, spillover at twice the load, agent cost against always-frontier, router APGR), the diagram, the five-minute quickstart and links to the rest.
- [ ] Move the long sections into `docs/guide.md`, or a few docs, keeping their substance, with `scripts/doc_pointers.py` passing.
- [ ] Near the top, a short demo of `scripts/demo.sh` as an animated SVG or GIF made with a Python tool run through uvx, or a static screenshot if that is not possible, and one chart of cost against quality for the routing arms, generated from saved results.
- [ ] Every number in `README.md` and `docs/writeup.md` comes from a saved summary through the generators, never typed by hand.

Acceptance: the README is under about 12 KB; every number in it is generated; a test checks its links and code pointers; `make reproduce` passes.

### M21. A study guide for the owner

Goal: `docs/walkthrough.md`, which prepares the owner for system-design interviews about Switchyard.

- [ ] The ten decisions that matter most: the utility score with its λ and μ, the pacing controller, calibrated quality predictors and the template-split bootstrap, APGR, the off-policy estimators (IPS, self-normalized and doubly robust), the bandit against greedy and why greedy won, cascades and verifiers, cache-aware cost and stickiness, spillover with a congestion price, and governance (budgets, approvals, leases) with the PII detector.
- [ ] For each, the problem, what we chose, the alternatives and why we rejected them, the code pointer, the number that shows it worked or did not, and three likely interview questions with short answers.
- [ ] A 60-second pitch and a five-minute architecture walkthrough script.

Acceptance: every decision has every part; every pointer passes the pointer check; every number comes from a saved summary through the generators.

### M22. An AgentLoop that can tell models apart

Goal: a hard AgentLoop tier on which the cheapest model clearly trails the strongest, so the agent experiments can show whether routing protects quality.

- [ ] Generate hard tasks from seeds, with program-checked oracles and a difficulty knob, that need 15 to 40 tool calls, hide facts across several tools that the agent must discover, include distractor tools and recoverable tool errors, and set policy rules the agent must not break.
- [ ] Calibrate the tier on real models within the cap, changing the task design and never the seeds, until the cheapest model lands at roughly 40-70% and the strongest at 80% or more.

Acceptance: every generated task's oracle passes its own grader at every difficulty; the calibration reports each model's success with Wilson intervals on a seed range fixed before it ran.

### M23. Agent experiments scored by outcomes

Goal: E6 and E7 scored by whether the task succeeded, rather than by agreement with answers that Claude Haiku mostly wrote.

- [ ] Re-run E6 and E7 on the hard tier, scored by task success from the oracles, with agreement kept as a secondary column.
- [ ] Where long-horizon-agents has a verifier, add an outcome-based score for its replays.
- [ ] Publish E7 again as a cost-quality frontier showing where balanced, economy and the cascade sit against always-cheap and always-frontier.

Acceptance: the E6 and E7 summaries carry success rates with Wilson intervals for every arm, and their tables and the frontier chart regenerate from those summaries.

### M24. Gateway overhead under concurrency

Goal: less latency added by the gateway at a concurrency of 64, in a single process.

- [ ] Profile the routed path under load with py-spy run through uv, and fix the biggest costs, such as ledger writes, trace export and the embedding of each routing text, by caching, batching or moving work off the event loop.
- [ ] Re-run E1 and publish the numbers before and after.

Acceptance: E1 publishes before and after numbers at a concurrency of 64, with the profile that guided each change; staying single-process unless a new ADR argues otherwise.

### M25. Router and judge quality

Goal: close part of the gap between the best learned router and the oracle, and let the judge read everything a request carries.

- [ ] Within the cap, try better features, the OpenAI models' tool-step data and calibration fixes, and publish the router result with intervals even if it does not move, recording in the write-up what failed.
- [ ] Let the judge see each request's tool definitions and response format, and for a long request keep the head, the tail and the tool results rather than cutting the oldest text.
- [ ] Re-measure the judge's agreement with the 150 reviewed answers.

Acceptance: a router evaluation with intervals is published whatever it shows; the judge's view carries tool definitions and the response format under a new rubric version; its agreement with the review is re-measured and published.

### M26. GPU runbook (code only until H3)

Goal: the GPU work runs end to end in one command as soon as a machine exists.

- [ ] One command, `make gpu-all`, which on a fresh NVIDIA machine sets up vLLM and llama.cpp, runs E2, E3, E4 and E9 and then the M17 specialist, writes the summaries and regenerates the README.
- [ ] `docs/gpu-runbook.md` with the exact steps, the GPU it expects, the expected run time and a cost estimate.
- [ ] The whole pipeline passes a dry run against the fakes in CI.

Acceptance: the dry run passes in CI; the runbook's steps match the Makefile; the real run waits on H3.

### M27. Routing changes nothing it should not

Goal: show that when an app allows only one model, a routed request reaches that model byte for byte as the same request pinned to it, apart from routing metadata, and so learn whether 'balanced' solving 1 of 8 hard tasks against pinned Claude Haiku's 5 in M23 was noise or a bug.

- [ ] `switchyard bench parity`, which runs each case twice, routed and pinned, on fresh gateways whose real Anthropic and OpenAI-compatible adapters sit in front of the fake server, records every request the adapters send, and compares path, headers and body, leaving out only each request's own trace headers. The cases cover chat, tools, streaming, the Anthropic format, AgentLoop sessions with a lease, scripted multi-step tool sessions that grow past the size at which cache breakpoints start, and long requests that need fitting.
- [ ] A test that runs every case, so CI fails when the two paths drift apart.
- [ ] Decide every difference found, such as cache breakpoints, compaction, tool translation or headers. Fix what is not intended with a regression test, and document what is in an ADR.
- [ ] Record the answer to the question of 'balanced' against pinned Haiku in the write-up, from the parity check and the intervals of M23's run, and confirm it with the rerun of M28.

Acceptance: every case sends the same requests on both paths; the parity summary is published and `make reproduce` repeats it; the ADR names what differs between the paths by design; the write-up gives the answer.

### M28. Escalate an agent session when it is struggling

Goal: an agent session that starts on a cheap model moves to the strong model when it shows trouble and stays there, which closes as much of the gap to the frontier model on the hard tier as the trouble signals allow, at a cost we measure.

- [ ] Trouble signals, worked out from each routed request of a session and the session's own state: tool results that report an error or a timeout, which in AgentLoop include the world's refusals of a forbidden or excessive call, earlier tool calls that named no offered tool or whose arguments did not fit its schema, a tool call made again with the same arguments, a request sent again by the client or retried by the gateway, and a session running past its expected length by a factor.
- [ ] An escalation policy, set for each app under `escalation`, with a threshold for each signal. When one is reached, the router narrows the session's candidates to the strong model and the session holds it, for a number of steps or for the rest of the session, which is the escalation's lease. When the strong model cannot serve, routing goes on as before and says why.
- [ ] Escalations in the decision trace, so `switchyard explain` shows the signals and the reason, in a column of the ledger's decisions, in a response header and in the spend lease's summary.
- [ ] The same signals tighten the cascade, through a `trouble` verifier that fails a cheap step's answer when it repeats an earlier tool call or when the session is in trouble, and runs on every step of a request with tools.
- [ ] Prove the policy on the fakes in CI, then re-run E7 on at least 40 hard-tier tasks at the highest difficulty with the same seeds for every arm. The arms in priority order, should money run short, are the new escalation arm, always-cheap, the cascade, always-frontier and 'balanced'. Thresholds are set on a pilot of a few tasks on seeds outside the evaluation range before the main run.
- [ ] Publish success with Wilson intervals, cost per success, escalation counts and paired comparisons between arms on the same tasks, regenerate the README table and the cost-quality chart, and write honestly whether escalation closes the gap to the frontier model and at what cost.

Acceptance: a fake session with trouble escalates, holds the strong model and shows it in `explain`, the ledger and its lease, in CI; the new E7 summary carries every arm the budget allowed with its interval and escalation counts, and the README and write-up regenerate from it.

### M29. Code for the specialist of M17, ready for the GPU

Goal: M17's fine-tuning as code that runs in one command on the GPU machine, so the GPU run is truly one command.

- [ ] Build a training set for one prompt family from verified answers, which are the local model's sampled answers that pass the family's programmatic scorer, with a held-out split that training never sees.
- [ ] Fine-tune a LoRA adapter with PEFT and TRL, evaluate it against its base model on the held-out items with intervals, serve it through vLLM's LoRA support and register it in the catalog as a local specialist the router can choose.
- [ ] Put the training dependencies in an optional extra, so the default install stays small.
- [ ] Unit tests on the fakes, and a slow CPU smoke test that trains a few steps on a tiny model and checks that the adapter loads and answers.
- [ ] Wire it into `make gpu-all` after E9, and give its time and cost in `docs/gpu-runbook.md`.

Acceptance: the pipeline passes its fake-backed tests and the dry run of `make gpu-all` in CI; the slow smoke test passes on this laptop's CPU; the default install does not pull the training dependencies; the real run waits on H3.

### M30. Release polish

Goal: a repository that looks finished to a visitor, with a release that summarizes what was built and measured.

- [ ] A CI status badge in the README template, and the README regenerated.
- [ ] The repository's topics, set with `gh repo edit --add-topic`.
- [ ] Release notes for `v1.0.0` rendered from the write-up's facts, saying what Switchyard is, the headline results table, what did not work and how to run it, in `docs/release-notes/v1.0.0.md`.
- [ ] After the write-up and the README are updated and `m30` is tagged, a GitHub release `v1.0.0` from that tag, made with `gh release create`, which is a release on GitHub and not a package. When the token cannot set topics or make a release, the notes wait in the repository and `PROGRESS.md` gives the exact commands.

Acceptance: the README shows the badge and regenerates; the notes come from saved results through the generators; the release exists, or `PROGRESS.md` holds the commands that make it.

### M31. Every single model on the same 40 hard tasks

Goal: know what each model solves and costs alone on the 40 hard tasks that the cascade and the escalation played in E7, so the two are judged against the cheapest single model that does the job and not only against the cheapest and the dearest one. A review of `v1.0.0` found that nothing did this, though Claude Sonnet 5.5 alone had solved 20 of 20 hard tasks for less than either of them cost.

- [ ] Let E7 play any model alone, each through a policy of the type 'fixed' that allows nothing else, so its requests are stored with a task and a prompt family, which a pinned request's are not, open each prompt with a reference of digits alone and of a fixed length, so the arms share their prompt families, and name the task in a header, so a session's first step is filed with the others. M32 learns from these sessions.
- [ ] Let a resumed run keep an arm's finished tasks without playing the rest, for the 21 tasks that Claude Fable 5.2 finished.
- [ ] Rehearse on the fakes, then resume run `20261222T102408Z` on `hard:40:2001:5` with GPT-6.1 Terra, Claude Sonnet 5.5, GPT-6 Luna, 'balanced' and GPT-6.2 Sol, in this order, which says whose tasks are bought first, changing nothing under `src/switchyard/agentloop/` before the run ends (ADR 0040).
- [ ] Name the model to beat, which is the cheapest single model that solved at least 38 of the 40 tasks, and compare every routed arm with it task by task, by McNemar's exact test and by what the two spent.
- [ ] Put every arm in the README's table and chart, with its cost a task.

Acceptance: a test on the fakes shows that an arm alone stores each step with the task and with a family that every arm shares, and that a label on it teaches the predictor something; the run bought no task twice; its summary carries every arm with its interval, its cost a task and its comparison with the model to beat; the README and the write-up regenerate from it; and the milestone spent at most 7 dollars.

### M32. Let the router learn from outcomes

Goal: tell the router how each agent task ended, and find out on tasks it has never seen whether a router that has learned this beats the best single model.

- [ ] Replay the published results of the 60 tasks that Claude Haiku 5.5, GPT-6 Luna and Claude Sonnet 5.5 all played, 40 variants and 20 hard ones, through `PriorPredictor` and the 'economy' policy, learning from a random half of each prompt family and testing on the other half, 300 times over, for several rules on how much evidence makes a family's own record trusted. It calls no model. Pick a rule, make it a setting and record why in an ADR.
- [ ] Report how each session of a finished run of E7 ended, as a label on every one of its requests through `/v1/feedback`, with a command of its own, so that a run teaches the router only when we ask for it.
- [ ] Write down the tasks, the arms and the rule for success, and commit them, before the paid test runs (ADR 0045).
- [ ] Learn on a copy of the ledger, because labels are not kept for each app and on the live one they would change how our own agents are routed, from M31's sessions, from Haiku on 20 of the same hard tasks and from `variants:40:11` played by Haiku, Luna, Terra and Sonnet.
- [ ] Test on `variants:40:12` and `hard:20:2101:5`, with 'economy' and 'balanced' after learning beside each of those four models alone, adding no label during the test.

Acceptance: `make reproduce` repeats the replay; the rule is a setting with a test and an ADR; the plan of the paid test is in a commit older than its first call; the published result says whether the router won, which it does when it solves at most 2 of the 60 tasks fewer than the best single model and costs at least 25% less, where the best single model is the cheapest of the four that solves at most 2 fewer than the one that solves the most; and the milestone spent at most 9 dollars.

### M33. A finish check in place of the signs of trouble

Goal: catch the sessions that the cheap model ends too early, which is how it fails most hard tasks, at the one moment it tries to end them, in place of signs of trouble that moved every session alike.

- [ ] A finish check that runs only when a request offers tools and the cheap model's answer calls none. It gives a checking model the whole conversation, as `judge_context` lays it out for the judge, and the final answer, and asks whether everything the user asked for is done. It uses only what the gateway sees, so nothing from AgentLoop's grader and no rule written for its tasks.
- [ ] When the check says that something is not done, the model to beat of M31 answers the request instead and keeps the session, so the client gets its next step rather than the early finish. The move shows in the trace, `explain`, the response header and the ledger, as the moves of M28 do.
- [ ] Test the check offline first, on the 40 sessions that Haiku played alone in E7, 22 of them solved, while the ledger still holds their payloads. Choose the checking model and the prompt on tasks 2001 to 2020, confirm them on 2021 to 2040, and report how many failures the check catches and how many solved sessions it flags.
- [ ] Play it live on `hard:40:2201:5` beside the model to beat alone, only if the offline numbers say that it can match that model's solve rate for less. If they do not, publish that and stop there.

Acceptance: a fake session that ends early is caught, moves to the strong model and keeps it, in CI; the offline result is published with its counts for both halves, and says whether the live run was earned; and the milestone spent at most 4 dollars.

### M34. Bring the catalog up to date

Goal: a catalog that names today's models at today's prices and says by itself when it has fallen behind, and a release that closes the round. It comes last, so M31 to M33 use the model versions that E7 used.

- [ ] Add Claude Opus 5.6, Claude Sonnet 5.6 and GPT-6.3 Astra, with every field read from the official pricing and model pages, keep the old entries, because published results name them, and check what GPT-6.2 Astra costs now that OpenAI's pricing page lists it only under its fast mode.
- [ ] Let an entry carry a price that starts on a date, so Gemini 3.8 Flash costs twice as much from 2027-01-01 without anyone editing the catalog that day.
- [ ] `switchyard catalog check`, which compares the catalog with each provider's own list of models, a free call, and reports new models, missing ones and entries older than 30 days. Tests and CI run it against the fakes alone.
- [ ] Open the README's results and the write-up with the answer to whether routing beats one good model, on hard tasks alone and on the mix, and release `v1.1.0` as `v1.0.0` was released (ADR 0041).

Acceptance: tests cover a price that changes on its date and each kind of finding of `catalog check`; the README and the write-up open with the answer and regenerate from saved results; the release exists on GitHub; and the milestone spent nothing.

### M35. A new install that learns from its own traffic

Goal: a gateway that starts with an empty ledger, which is the database that holds every request and every label, comes down to about the README's cost a task by learning only from sessions that its own router chose. A review of `v1.1.0` found that it never does. No model clears the default quality floor of 0.85 on the catalog's guess alone, so the router takes the highest guess, which is the dearest model, and only the model it picks ever earns a label. Exploration, which is sending some traffic to a model that the router would not pick, cannot help either, because it is off by default, capped at 5% and closed to every model whose estimate is more than 0.05 under the floor, which shuts out the two cheapest for good.

- [ ] Decide exploration once, at a session's first request, and hold it for the whole session, where it is drawn for every request today and so changes the model in the middle of one. A session that more than one model served must not give a model full credit for steps that it did not play. Each has a regression test.
- [ ] Replay the rule below offline with the real router, in the style of `switchyard bench labels`, and record it in an ADR. For every app, the router serves a role with the cheapest model that clears the floor with labels of its own on that role, or else with the cheapest whose estimate is at least 0.80. For an app that opts in, about a tenth of a role's sessions go, whole, to a cheaper model that is not proved yet, and a trial ends after two failures.
- [ ] Never count a floor that the catalog's guess clears by itself as proof, because Claude Opus 5.5 would then keep every role at a floor of 0.75, and never drop the serving model after a fixed number of failures, because the same limit that ends a trial would in the end throw out a good one.
- [ ] Keep today's exclusions for private data and strict floors, and keep the logged propensities, which are the chances with which each model was chosen, exact, or say in the ADR why they cannot be.
- [ ] Commit the plan and the rule for success, then test live from an empty ledger of its own on 300 new tasks, 200 variants and 100 hard ones on seeds that nothing has used, reporting how each session ended through `/v1/feedback` as it goes, beside GPT-6.1 Terra alone on the same tasks. Publish the result either way, with its learning curve.

Acceptance: a session that explores keeps one model to its end in a test, and a session of two models credits each only with what it played; `make reproduce` repeats the replay, and the rule it chose is a setting with a test and an ADR; the plan of the live test is in a commit older than its first call; the published result says whether the router won, which it does when it costs at least 20% less than Terra alone over all 300 tasks, learning included, and solves at most 10 fewer; and the milestone spent at most 9 dollars.

### M36. The same question on a public benchmark

Goal: find out whether routing still wins on agent tasks that we did not write, because every agent result until now is on AgentLoop, which is our own.

- [ ] Use the English text tasks of tau-bench (`github.com/sierra-research/tau2-bench`, MIT), a public benchmark in which an agent serves a simulated customer, from its airline, retail and telecom domains, 50 tasks each, which gives three natural roles. Pin a commit, install it with uv in a git-ignored environment of its own, copy none of its tasks into this repository and submit nothing to its leaderboard.
- [ ] Point its agent at the gateway, first by trying `api_base` in `--agent-llm-args`, because it calls models through LiteLLM, a library that speaks to many providers, and its README does not say how to set a base URL. The gateway key stays in the environment and never in the arguments. Pin the simulated customer to one cheap model that never goes through the router, and count its cost apart.
- [ ] Commit the split and the rule for success before the first paid call. Then use `--dry-run`, and after it a pilot of 5 tasks a domain on GPT-6 Luna, Claude Haiku 5.5 and GPT-6.1 Terra, to learn what a task costs and how often each model solves one. When the full test cannot fit the cap, shrink it and say so.
- [ ] Learn on half of each domain, reporting each learning task's reward through `/v1/feedback`, and test on the other half with Luna, Haiku, Terra and 'economy', adding no label during the test. When all three domains need the same model, routing has nothing to win, so publish that and stop.

Acceptance: the plan is in a commit older than the first paid call; no task of the benchmark and no key is in the repository; the published result names the commit of the benchmark, gives each arm's solved tasks and cost for each domain with the simulated customer's cost beside them, and says whether 'economy' won by the rule of the plan; and the milestone spent at most 16 dollars.

### M37. Latency learned from the ledger

Goal: predict how long each hosted model takes from how long it took, where every one of them gets the same guess today, 800 ms to the first token and 60 tokens a second, although the ledger stores real timings and section 10.5 asks for them.

- [ ] Work out each hosted model's time to first token and output speed from the ledger's own rows, falling back to the catalog's `latency_prior` until there are enough of them, and fill those priors from our saved runs.
- [ ] Show the error before and after on rows that the estimate has not seen.
- [ ] Keep the routing decision as fast as it is now.

Acceptance: a test shows that the estimate follows the ledger's rows and falls back without them; the error before and after, on unseen rows, is published for each model; the overhead check of the nightly run and the decision-time test pass as they do now; and the milestone spent nothing.

### M38. README, housekeeping and v1.2.0

Goal: a front page that opens with the result that matters and says how far it reaches, and a release that closes the round.

- [ ] Lead the README with that result, give the test on the mix of roles a chart of its own, and add the saving against GPT-6.1 Terra by the share of easy work, worked out from the saved costs of each role.
- [ ] Say plainly that a rule written by hand, GPT-6 Luna for the easy roles and Terra for the hard one, would have done the same, and that the router's value is finding it without anyone writing it. Add to the limitations that AgentLoop is our own, beside what M36 found.
- [ ] Have `switchyard config init` leave out the models that the catalog marks as unmeasured, and say so in its notes, because two of them can answer 400 once a long conversation has been trimmed.
- [ ] Upgrade pillow once its version 13.1.0 is out, which its maintainers plan for 2027-01-02, so the nightly audit passes.
- [ ] Release `v1.2.0` as `v1.1.0` was released (ADR 0041).

Acceptance: the README opens with the answer, its charts and its numbers regenerate from saved results, and it names what a hand-written rule would have done; a config written for both keys holds no unmeasured model; the release exists on GitHub; and the milestone spent nothing.

### M39. A serving rule that does not overspend

Goal: a default serving rule that never costs much more than one good model would. A review of `v1.2.0` sent sessions through the real gateway with the config that `switchyard config init` writes, on fake models whose sessions ended as well as our published pass rates say, and found two situations in which the rule of M35 overspends.

In the first no model reaches the floor. On work like tau-bench, where GPT-6 Luna, Claude Haiku 5.5 and GPT-6.1 Terra each solve about three tasks in four, the router gives up on Terra and climbs through Sol, Sonnet, Opus, Astra and Fable, which over 300 sessions costs 2.5 to 8 times what Terra alone would, for about as many solved tasks when the dearer models solve 75% to 80%. M36 did not show this, because its router had three models to choose from and a floor beside Terra's own record, which neither the README nor the write-up says. In the second a cheaper model arrives after a dearer one has proved itself. An install that starts with an Anthropic key alone proves Claude Sonnet 5.5, and when an OpenAI key is added 60 sessions later it stays there, at 3.8 times Terra's cost without exploration and about 1.5 times with it, because a proved model always goes ahead of a likely one. A ledger of `v1.1.0` with labels for Claude Fable 5.2 alone does the same at 17 times Terra's cost.

- [ ] Add both situations to `switchyard bench cold-start` beside the fresh install, and reproduce them before the rule changes.
- [ ] Serve the cheapest model that is either proved or likely, and when the app's reference model cannot reach the floor on its own record, let the floor drop to 0.06 under that model's estimate. The reference model is a setting of the app, whose default is the cheapest model that is likely before there are any labels, which is Terra with an OpenAI key. Take a better rule if the replay shows one, and record the choice in an ADR. Strict floors, private data, exact propensities and the `x-switchyard-degraded` header stay as they are.
- [ ] Say in the ADR and the guide what this costs, which is that the router no longer looks for a dearer model that would do better, so an app that wants one names a dearer reference model.
- [ ] Say in the README that a new install saves money only when its app sets `explore: true` and reports how each session ended to `POST /v1/feedback`, and that without `explore` every role stays on Terra, with the config line and one `curl`. Say there and in the write-up how the router of the tau-bench test was set up, and have `switchyard config init` mention `explore` in its notes.
- [ ] Store the cost that OpenRouter reports for a call, which the `cost_field` of its provider profile names and nothing reads, or remove the field and mark that part of the design as not built.
- [ ] Release `v1.2.1` as `v1.2.0` was released (ADR 0041), with notes that name both situations as flaws of `v1.2.0`.

Acceptance: over at least 100 draws of each situation both cost at most 1.1 times what Terra alone does without exploration and less than Terra with it, and the first solves at most 5 points fewer tasks than Terra; a fresh install on AgentLoop's mix costs no more than under the rule of `v1.2.0` and fails at most 3 more tasks in 300; if no rule meets this, the ADR says so and the closest one is kept; the release exists on GitHub; and the milestone spent nothing.

### M40. Old labels fade

Goal: a router that notices when a model gets worse, however long that model did well before. A review of `v1.2.1` found that M39 works, because every check passes on a fresh clone and replays through the real gateway confirm that both situations in which `v1.2.0` overspent are mended. It also found that the router never forgets. Every label ever stored is loaded when the gateway starts and all of them count alike, so the longer a model has done a role well, the longer it keeps the role after it gets worse, for example because its provider changed it or because we changed a prompt.

The review measured this with the replay of `switchyard bench cold-start`, under the default rule with `explore` on. When GPT-6 Luna serves the five easy roles well for 1,500 sessions, which is about 200 a role, and then solves nothing, no role leaves it in its next 40 sessions, and 201 of the next 300 sessions fail, where GPT-6.1 Terra alone fails about one. When Luna drops to 50% instead, 105 fail, and at 70%, 64. After only 300 good sessions a role still sees nine failures in a row before it leaves. It is the same through the real gateway, where Claude Haiku 5.5 dropped to 70% after 300 sessions and 9 of its 15 roles were still on it 300 sessions later. It also works the other way, because `exploration.max_failures` counts failures for ever, so when Luna starts to solve 99% of the hard role after 600 sessions, it gets none of it in the next 900.

- [ ] Add these situations to `switchyard bench cold-start` and reproduce them before the rule changes, with one more in which the cheap models solve 88% of the easy roles, because that is where forgetting costs something.
- [ ] Count only recent labels. The best rule that the review tried is each model's last 30 session labels of a role, in the sums by role, by task and by model alike, under which a role leaves a worsened model after 6 failures in the median, whatever came before. Steady work then costs what it did, and at 88% the cost goes from 0.70 to 0.73 times Terra's, with fewer failures.
- [ ] Let old labels also lapse with age, so that two old failures no longer bar a model for ever.
- [ ] Put both limits under `router.prior`, where null means no limit, as before. Take a better rule if the replay shows one, and write an ADR that says what the rule gives up.
- [ ] Make the estimates after a restart exactly those of the running gateway, also when a label was replaced. The function that loads the labels does not read them in order before this milestone.
- [ ] When a role leaves a model because its recent labels got worse, report it in the log, in a metric and in the anomalies of the daily summary, with the role, the model and its recent record.

Acceptance, over at least 100 draws: a role leaves a model that drops to 0%, 50% or 70%, after 300 or 1,500 good sessions, after at most 7 failures in the median and 9 in the worst twentieth; all 16 limits of M39 still hold; a fresh install over 900 sessions costs at most 3% more than under the rule of `v1.2.1` and fails at most 6 more; a model that becomes good serves at least half of the role's sessions once its old failures have lapsed; and the milestone spent nothing.

### M41. The rule tested live, once

Goal: live results that the README can show for the rule that an install really gets, because those it shows before this milestone were played under the rule of `v1.2.0`.

- [ ] Commit the two rules for passing below before any paid call, publish what comes out even if it fails, and stop at 8 dollars for the two tests together.
- [ ] Play a new install with the config that `switchyard config init` writes plus `explore: true`, an empty ledger and the same 300 tasks as the live test of M35. Compare it with Terra's saved results, so that Terra is not paid for again. It passes if it costs at least 20% less than Terra and fails at most 10 more tasks.
- [ ] Play tau-bench with that same default config, in which every model is allowed and the floor is 0.85, on the same 150 tasks as M36, beside Terra's saved results. It passes if it costs no more than Terra and solves at most 5 points fewer.
- [ ] Put these results in the README in place of the older ones.

Acceptance: both rules are in a commit older than the first paid call; both results are published, whether they pass or not, and the README shows them; and the milestone spent at most 8 dollars.

### M42. Docs that a newcomer can read, the last chores and v1.3.0

Goal: a repository that someone new to it can read from the front page on, and a release that closes the round.

- [ ] Make `PROGRESS.md`, which has grown to 11,000 words, one page with what is done, what is next, what waits on the owner and a table with one line for each milestone, and move the old text to `docs/history.md`.
- [ ] Split every paragraph of more than 120 words in the README, the guide, the write-up and `docs/HANDOFF.md`, which are 5, 42, 31 and 6 before this milestone, and add a test that keeps it so. Every number stays generated.
- [ ] Do the same for `docs/integration.md`, `docs/architecture.md` and `docs/walkthrough.md`, which hold 24 such paragraphs together, and add the three to that test.
- [ ] Shorten the README so that a newcomer sees, in this order, what Switchyard is, one table of results, when routing helps and when one cheap model is enough, and the quickstart. The rest can go to the write-up.
- [ ] Upload the overhead runs of the nightly job only when the night failed, and keep them for 7 days, because it uploads 106 to 136 MB of them every night, although its step says that it is for a night that failed.
- [ ] Once pillow 13.1.0 is on PyPI, which is planned for 2027-01-02, upgrade it, run the audit and the nightly job, and finish M38 with its tag. The advisory names no fixed version yet, so if the audit still flags 13.1.0, tell the owner and do not ignore it.
- [ ] Write a short, friendly comment for the pull request that sets `cost_field`, which M39 removed, and show it to the owner, who decides whether to post it and what becomes of the pull request.
- [ ] Release `v1.3.0` as `v1.2.1` was released (ADR 0041), with notes that name the flaws of M40 and M43 and the live test of M41 that missed its limit by three tasks.

Acceptance: no paragraph of the seven documents has more than 120 words, which a test checks; `PROGRESS.md` is one page; the audit and the nightly job pass with the new pillow, or the owner knows why they do not; the release exists on GitHub; and the milestone spent nothing.

### M43. Know a role even when its prompt changes

Goal: a router that knows a role again when its prompt holds a customer's name, a written date or text that the app looked up. A review of commit `a7ca3b5` found that M40, M41 and the docs of M42 work, and it found one new flaw, which `v1.2.1` has as well. A role is a hash of the exact system prompt, with only its digits masked, and of the names of its tools, so a prompt that holds anything that changes from session to session keeps making new roles. The router then never learns which role is hard, and a cheap model that does the easy work well keeps getting the hard work too.

The review played the config of `switchyard config init` with `explore` on through the real gateway, on fake models, over 600 sessions of AgentLoop's mix of roles, and the numbers here are medians over 8 installs. When the prompt was the same every time 14 sessions failed, 5 of them in the last 300. With a customer's name in the prompt 64 failed, from 17 in the best install to 101 in the worst, and 45 of the 64 in the last 300. With the sentence 'Today is Saturday, January 2, 2027.' 58 failed, 30 of them in the last 300. With the name and a `family` tag that names the role 15 failed, and GPT-6.1 Terra alone fails about 2. The daily summary showed no anomaly for the prompts with a name, and only this design says that the `family` tag exists.

- [ ] Reproduce it in `switchyard bench cold-start` before the rule changes, with a customer's name, a written date, 40 and 400 words of looked-up text, and six roles that share one set of tools and differ in one sentence of the prompt, each with a customer's name.
- [ ] Let an app name its role in a header such as `x-switchyard-role`, which does what the `family` tag did before this milestone. Show it in the README's quickstart, the guide and `docs/integration.md`, and say when an app needs it.
- [ ] When the app names no role, recognize it within that app by what stays the same in the prompt. The review tried a rule in memory, by which a new prompt joins the known role with the same tools when it holds at least 80% of that role's runs of three words, and the role then keeps only the runs that both share. With six roles on one set of tools the name then went from 85 failures to 15 and the date from 58 to 15, and no roles were mixed up. With 40 words of looked-up text 72 sessions still failed, so find something better for that or leave it to the header. Take a simpler rule if the replay shows one.
- [ ] Store hashes only, never the text of a prompt. Roles survive a restart, the roles that an existing ledger knows keep their labels, and a prompt's role is worked out once for each prompt text.
- [ ] Warn when roles cannot be recognized. When more than half of an app's last 50 sessions had a role that was never seen before, say so in the log, in a metric, on the admin pages and in the anomalies of the daily summary, and say what to do about it.
- [ ] Write an ADR that says what the rule gives up, such as two roles that differ in only a few words.

Acceptance, over at least 100 draws of 600 sessions: with a name or a written date at most 3 more sessions fail than with a fixed prompt, and the cost stays within 5%; the six roles that share their tools are never mixed up; with a fixed prompt nothing changes, and all limits of M39 and M40 still hold; an app whose prompts cannot be matched gets the warning within 100 sessions, and an app with fixed prompts never does; the nightly overhead check still passes; and the milestone spent nothing.

## 20. Testing strategy

Everything runs offline against fakes by default; real SDKs check compatibility; property tests guard money, budgets, translation and context; and anything needing a GPU, keys or Docker is marked and skipped with a stated reason.

### 20.1 Layers and markers

| Layer | Directory | Runs | Scope |
| --- | --- | --- | --- |
| Unit | `tests/unit` | every commit | Pure logic with injected clock and RNG |
| Property | `tests/property` | every commit | Hypothesis; 100 examples locally, 500 in CI, 2,000 nightly |
| Contract | `tests/contract` | every commit | Adapters against fixtures, mocked with respx |
| Integration | `tests/integration` | every commit | Gateway and fake server over HTTP on loopback |
| Conformance | `tests/conformance` | every commit, via `make smoke` | Real OpenAI and Anthropic SDKs against the gateway (§20.4) |
| Simulation | `tests/sim` | nightly | Simulator scenarios (§20.8) |
| Load | `scripts/overhead.sh` | nightly | Overhead regression (§20.7) |
| End to end | `tests/e2e` | on demand | Real backends |

Markers: `slow`, `gpu`, `paid`, `docker`, `llamacpp` and `flaky_quarantine` (§20.9). A test whose requirement is missing is skipped with a reason, never passed silently.

### 20.2 Network and spend in tests

- pytest-socket blocks the network for every test. Integration and conformance tests may reach only `127.0.0.1` and `::1`.
- Tests that need a real tokenizer from the Hub are marked `slow`, and only they may download, into the normal Hugging Face cache outside the repo. Every other test, and `make smoke`, sets `router.embedder.model: hash`, a deterministic 384-dimension feature-hashing embedder that needs no download.
- `paid` tests need `SWITCHYARD_ALLOW_PAID=1` and run through the spend guard, with a cap of $0.05 per test and a cap per session.

### 20.3 Fakes and planted structure

- Every component has a fake to test against: the fake provider and server (§10.7), a manual clock, a seeded RNG, a fake metrics endpoint, an NVML stub and a Docker runner that records commands.
- **Planted-structure tests** check that learning finds what was planted: routers recover the skill table (§10.7); cascade thresholds land near the optimum computed analytically for the planted distributions; pacing converges in simulation; off-policy intervals cover the true value.

### 20.4 SDK conformance suite

The real `openai` and `anthropic` SDKs, pinned as development dependencies, run against the gateway with fake backends. `make smoke` starts two `switchyard fake-backend` servers, on ports 8001 and 8002, and a gateway on `tests/fixtures/smoke.yaml`, which binds `fake/small` to the first through the `vllm` profile and `fake/large` to the second through the `generic` profile, so requests cross real HTTP and the `openai_compat` adapter. SDK clients are built with `max_retries=0`, so the SDKs' own retries cannot hide the errors the suite asserts.

- **OpenAI SDK:** non-streaming text; streaming with `include_usage`; single and parallel tool calls with results; strict `json_schema`; `stop`, `max_completion_tokens` and `seed`; controls through `extra_body`; the trace through `model_extra["switchyard"]`; and errors (401, 400 for an unknown field, 403 `loop_detected`, 422, 429 with `Retry-After`, a mid-stream error) raising the right SDK exception classes.
- **Anthropic SDK:** non-streaming messages; streaming events in order (`message_start`, `content_block_*`, `message_delta`, `message_stop`); `tool_use` and `tool_result`; system prompts; `cache_control` pass-through; `thinking` blocks with a fake signature; `count_tokens`; errors, including 529 `overloaded_error`.
- **Cross-format:** an OpenAI client reaching an Anthropic-backed model (mocked with respx), and an Anthropic client reaching an OpenAI-compatible fake.
- **Pydantic AI smoke test** (optional development dependency): an agent with one tool works through Switchyard.

### 20.5 Property-based tests

| Property | Section |
| --- | --- |
| Translation round trips are lossless | §6.3 |
| Usage invariants hold | §6.1 |
| Cost is non-negative and monotone, cache reads never cost more, and nanodollar sums are exact | §8 |
| Context-fitter invariants hold | §9.2 |
| Reservations never overspend or deadlock under random concurrent interleavings (an asyncio scheduler with random yields) | §11.2 |
| Any single-row change to the audit log is detected | §11.7 |
| The same inputs give the same decision-trace hash | §7.1 |
| Rate limiters never admit more than capacity in any window | §12.4 |
| Changing any number or entity defeats a semantic-cache hit | §9.6 |

### 20.6 Contract fixtures

- Fixtures live in `tests/fixtures/providers/<provider>/<case>.json` and hold the request, the response or SSE transcript, and headers, plus the source URL and date.
- They start hand-written from official API reference examples (M2). After H2, `pytest --record-fixtures` replaces them with recorded ones through the spend guard, removing `authorization`, `x-api-key`, `set-cookie` and similar headers before saving.

### 20.7 Fault injection and load

- The fake's failure settings drive tests of backoff timing (with the manual clock), breaker transitions, fallback chains, mid-stream drops, slow clients and backpressure, cancellation on client disconnect, and the loop guard with a fake runaway agent.
- The gateway's overhead under load is measured and not tested. The nightly job runs E1 at a concurrency of 16 through a zero-latency fake upstream, for the current commit and the last release in turns on one machine, and flags a growth of more than 20% (§17.5).

### 20.8 Simulation tests

With fixed seeds and tolerance-based assertions on summary metrics: pacing convergence, spillover against latency targets, the congestion-price effect, residency switching without thrashing, and bandit regret.

### 20.9 Coverage and CI

- Line coverage of 85% or more overall, and branch coverage of 95% or more for `cost`, `governance.budgets`, `governance.reservations`, `context.fitter` and `providers.translate`.
- No `xfail` without an entry under Known issues in `docs/history.md`.
- An intermittently failing test is fixed in the same session, or quarantined with `@pytest.mark.flaky_quarantine` and a Known-issues entry. Quarantined tests run nightly only.
- CI uses Python 3.12 on Ubuntu; macOS MAY be added to the nightly run.

## 21. Risks, decisions and open questions

The biggest risks are churn in provider and vLLM interfaces, a judge that disagrees with people, and scope creep; each has a mitigation built into the plan, and the eight starting decisions below are written as ADRs in M0.

### 21.1 Risks

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Local models handle too little personal traffic, so savings are small | medium | medium | Still a valid, publishable result; cache and cascade savings count too; E5 reports whatever is measured |
| Provider API fields change mid-build | high | medium | Canonical layer, contract fixtures, the M2 verification step and the changelog |
| Prices drift | high | low | `as_of` and `source` per catalog entry, unpriced models excluded |
| No GPU for a long time | medium | high for M10–M11 | Fakes, llama.cpp, rented GPU hours via H3, results labeled by hardware |
| vLLM flags and metric names change | high | low | Pinned version, flag validation against `--help`, one metric-name table |
| The judge is biased or miscalibrated | medium | high | Position swapping, calibration to κ ≥ 0.6 against code-scored items or human labels, biases reported |
| The router overfits public suites | medium | medium | Personal suites, held-out splits by prompt family, drift monitoring |
| The semantic cache returns a wrong answer | medium | high | Opt-in only, guards, the E10 near-miss set, a short TTL |
| Token-estimate error breaks reservations | low | medium | Margins, calibration, exact local counts, overrun alerts |
| Scope creep | high | medium | Gates; every milestone shippable alone; M17 optional |
| Trading prompts leak | low | high | Sensitivity routing, local judge for private data, no text in reports, gitignored datasets |
| A provider's terms are broken | low | high | §16.6 and ADR 0007 |
| A Python gateway is too slow | low | medium | The E1 budget, the pass-through fast path, profiling; moving the hot path to Rust stays a non-goal |
| Streaming edge cases differ by SDK | medium | medium | The conformance suite with the real SDKs (§20.4) |
| Synthetic suites do not match real traffic | medium | medium | Families mirror the target roles and templates are held out; after launch the online loop retrains on real traffic, with drift alerts (§14.8) |
| An automatic promotion makes routing worse | low | medium | Offline gates against every baseline, shadow and canary with automatic rollback, and `lifecycle.promotion: manual` for sign-off |

### 21.2 Initial decisions

| ADR | Decision | Why | Revisit when |
| --- | --- | --- | --- |
| 0001 Single process | One uvicorn worker on asyncio; budgets, sessions and rate limits in memory | Exact accounting and simplicity at personal scale | More than one host, or sustained load near 1,000 requests per second |
| 0002 Stack | §17.2, with versions locked in `uv.lock` | Mature ecosystem; matches the trading-agents stack (FastAPI, async SQLAlchemy) | A dependency is abandoned |
| 0003 Formats | OpenAI Chat Completions and Anthropic Messages inbound, one canonical model; Responses API as a stretch | Covers both SDKs and Pydantic AI | A Responses-only client appears |
| 0004 Storage | SQLite in WAL mode, Parquet exports, integer nanodollars | No operations work, easy analysis, exact money | Write contention, or a second host |
| 0005 Budgets | Worst-case reservations, synchronous budget events, conservative crash recovery | No overspend under concurrency | Never, without a replacement that keeps the guarantee |
| 0006 Stickiness | Emerges from cache-aware cost plus hysteresis | No magic constants, and measurable in E6 | E6 shows a fixed rule does better |
| 0007 Provider terms | No model trains on API output text; routers train on scores; terms checked per provider | Legal and ethical | Terms change |
| 0008 Embeddings | fastembed `bge-small-en-v1.5` in ONNX, in process, micro-batched | Fast, with no torch in the gateway | E1 or E5 shows a better trade-off |

Budget events in ADR 0005 are written in their own small transaction, on a dedicated connection, before dispatch. Everything else goes through the batched ledger writer (§13.1).

### 21.3 ADR template

```markdown
# NNNN. Title

Date: YYYY-MM-DD. Status: proposed | accepted | superseded by NNNN.

## Context
What forces the decision, citing DESIGN.md sections.

## Decision
What we do, in one paragraph.

## Consequences
What gets easier, what gets harder, and what we will measure.

## Alternatives considered
Each with one line on why not.
```

### 21.4 Open questions for the human

None of these block work. Claude Code proceeds on the default in parentheses, and the human can change any of them later.

1. Which GPU, if any, and is it owned or rented? (None: the `cpu-dev` profile.)
2. Which provider keys? (None: fakes only.)
3. Budget limits per app? (The §18.3 placeholders.)
4. Should the trading-agents app default to `internal` or `private`? (`internal`.)
5. Electricity price and GPU amortization for owned hardware? (The §18.3 placeholders.)
6. License? (Apache 2.0.)
7. Keep the name Switchyard? (Yes.)

## 22. Appendix

The formulas the code implements, the vocabulary the doc uses, and the sources it relies on.

### 22.1 Formulas

Utility (§7.6), with log-normal latency L \~ LogNormal(m, s²) and target S, so the expected relative overshoot has a closed form (Φ is the standard normal CDF):

```latex
U(m) = \hat q - \lambda \hat c - \mu \hat v,\qquad
\hat v = \frac{1}{S}\left[e^{m + s^2/2}\,\Phi\!\left(\frac{m + s^2 - \ln S}{s}\right) - S\,\Phi\!\left(\frac{m - \ln S}{s}\right)\right]
```

Prior predictor (§7.5): s acceptable out of n labels, shrunk toward the model's overall mean q̄ with prior strength κ₀:

```latex
\hat q = \frac{s + \kappa_0 \bar q}{n + \kappa_0},\qquad
\mathrm{std}(\hat q) = \sqrt{\frac{\hat q\,(1-\hat q)}{n + \kappa_0 + 1}}
```

Costs (§8.3–§8.4), the cache-write rule (§9.4) and KV bytes per token (§9.7):

```latex
\hat c_{api} = p_{in}\left(T_{unc} + r_{read}\hat T_{read} + r_{write} T_{write}\right) + p_{out}\,\mathbb{E}[T_{out}],\qquad
g = \frac{T_{unc}}{\Theta_{prefill}} + \frac{\mathbb{E}[T_{out}]}{\Theta_{decode}(B)},\qquad
\hat n\,(1-r_{read}) > r_{write}-1,\qquad
b_{kv} = 2 L H_{kv} d_{head} s_{kv}
```

Pacing (§8.6) and break-even (§8.7):

```latex
\lambda_{t+1} = \mathrm{clip}\left(\lambda_t\, e^{\eta (S_t - B F(t))/B},\ \lambda_{min},\ \lambda_{max}\right),\qquad
u^{*} = \frac{F_h\, g}{3600\, c_{api}}
```

Amortized fixed cost per hour for an owned GPU, and energy per output token:

```latex
F_h = \frac{\text{purchase price}}{\text{lifetime hours}} + \bar P_{kW}\cdot \text{price per kWh},\qquad
\text{J per token} = \frac{\int P(t)\,dt}{T_{out}}
```

Wilson interval for an observed rate p̂ over n items, at z = 1.96 (§14.6):

```latex
\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}
```

Paired sample size for McNemar's test, with discordant share ψ and difference δ (§14.6). With ψ = 0.15 and 80% power, δ = 0.05 needs about 470 items and δ = 0.03 about 1,300:

```latex
n = \frac{\left(z_{1-\alpha/2}\sqrt{\psi} + z_{1-\beta}\sqrt{\psi - \delta^2}\right)^2}{\delta^2}
```

Router metrics (§14.7):

```latex
\mathrm{PGR} = \frac{q_{router} - q_{weak}}{q_{strong} - q_{weak}},\qquad
\mathrm{APGR} = \frac{1}{101}\sum_{k=0}^{100} \mathrm{PGR}(k\%),\qquad
\mathrm{ECE} = \sum_b \frac{n_b}{N}\left|\mathrm{acc}_b - \mathrm{conf}_b\right|,\qquad
\mathrm{Brier} = \frac{1}{N}\sum_i (\hat q_i - y_i)^2
```

Off-policy estimators (§14.8), for logged actions aᵢ with propensities pᵢ, rewards rᵢ, a target policy π and a reward model r̂:

```latex
\hat V_{IPS} = \frac{1}{n}\sum_i \frac{\mathbb{1}[\pi(x_i)=a_i]}{p_i} r_i,\qquad
\hat V_{SNIPS} = \frac{\sum_i w_i r_i}{\sum_i w_i},\quad w_i = \frac{\mathbb{1}[\pi(x_i)=a_i]}{p_i},\qquad
\hat V_{DR} = \frac{1}{n}\sum_i \left[\hat r(x_i,\pi(x_i)) + w_i\left(r_i - \hat r(x_i,a_i)\right)\right]
```

Population stability index for drift (§14.8), over bins with actual share aᵢ and expected share eᵢ:

```latex
\mathrm{PSI} = \sum_i (a_i - e_i)\ln\frac{a_i}{e_i}
```

### 22.2 Glossary

| Term | Meaning |
| --- | --- |
| TTFT | Time to first token |
| TPOT | Time per output token after the first |
| ITL | Inter-token latency: the gap between consecutive streamed tokens |
| E2E | End-to-end request latency |
| Goodput | Requests per second that meet every latency target |
| Prefill, decode | Processing the prompt, then generating tokens one at a time |
| KV cache | Per-token attention keys and values kept on the GPU during generation |
| Prefix caching | Reusing KV cache, or a provider's prompt cache, for a shared prompt prefix |
| Continuous batching | Adding and removing requests from the running batch every step |
| MoE, active parameters | Mixture-of-experts model; the parameters used per token, fewer than the total |
| FP8, AWQ, GPTQ, GGUF, MXFP4 | Weight formats and quantization methods with different speed and quality trade-offs |
| Speculative decoding | A cheap draft proposes tokens and the model verifies several at once |
| LoRA | A small trainable adapter on top of frozen weights |
| PGR, APGR, CPT | Performance gap recovered, its average over cost levels, and the cost needed to reach a given gap |
| ECE, Brier | Calibration measures: how well predicted probabilities match outcomes |
| LCB | Lower confidence bound: mean minus z standard deviations |
| IPS, SNIPS, DR | Off-policy estimators using logged propensities |
| PSI | Population stability index, a drift measure |
| Prompt family | Requests of one role of an app, which share a tool set and what stays the same in their system prompts (§7.2) |
| Reservation | Worst-case cost held against budgets before a call, settled to actual cost after |
| Lease | A budget envelope for one agent run |
| Cascade, verifier | Try a cheap model first, and a check that decides whether to escalate |
| Shadow, canary | A candidate policy deciding without acting, then serving a small share of traffic |
| Nanodollar | 10⁻⁹ USD, the ledger's unit of money |
| ULID | Lexicographically sortable unique ID |

### 22.3 Sources

As of 2026-11-29.

- Routing research: [RouteLLM](https://arxiv.org/abs/2406.18665), [RouterBench](https://arxiv.org/abs/2403.12031) and [its dataset](https://huggingface.co/datasets/withmartian/routerbench), [FrugalGPT](https://arxiv.org/abs/2305.05176), [AutoMix](https://arxiv.org/abs/2310.12963), [Hybrid LLM](https://arxiv.org/abs/2404.14618), [Cascade routing](https://arxiv.org/abs/2410.10347), [CARROT](https://arxiv.org/abs/2502.03261), [vLLM Semantic Router](https://vllm.ai/blog/semantic-router).
- Serving and scheduling: [vLLM releases](https://github.com/vllm-project/vllm/releases), [vLLM metrics](https://docs.vllm.ai/en/latest/usage/metrics/), [vLLM sleep mode](https://docs.vllm.ai/en/latest/features/sleep_mode/), [vLLM tool calling](https://docs.vllm.ai/en/latest/features/tool_calling/), [vLLM structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/), [vLLM online serving](https://docs.vllm.ai/en/latest/serving/online_serving/), [vllm bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve/), [GuideLLM](https://github.com/vllm-project/guidellm), [llm-d KV-cache-aware routing](https://developers.redhat.com/articles/2025/10/07/master-kv-cache-aware-routing-llm-d-efficient-ai-inference), [llm-d inference simulator](https://llm-d.ai/docs/architecture/Components/inference-sim).
- Gateways: [LiteLLM](https://github.com/BerriAI/litellm), [OpenRouter](https://openrouter.ai/docs), [TensorZero](https://github.com/tensorzero/tensorzero).
- Provider caching: [Anthropic prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching), [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching).
- Economics: [Inference economics of coding agents, cloud versus on-premise](https://arxiv.org/abs/2607.13080).
- Models: [Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/), [Qwen 3.8 overview](https://www.lindy.ai/blog/qwen-3-8), [open-model roundup, November 2026](https://www.thundercompute.com/blog/best-open-source-llms).
- Telemetry: [OpenTelemetry GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai).
- Tooling: [Claude Code settings](https://code.claude.com/docs/en/settings).
