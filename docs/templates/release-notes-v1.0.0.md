# Switchyard `v1.0.0`

Switchyard is a self-hosted gateway for large language models, which means one endpoint that our apps call in place of each provider's API, and it sends each request to the cheapest model that is likely to answer it well. For every request it predicts each candidate model's chance of an acceptable answer, its cost and its latency, picks a model within the app's budget, latency target and privacy rules, and logs the decision with every reason, while an offline loop of evals, replay and simulation checks that routing kept quality. This release closes the plan in `docs/DESIGN.md`, apart from the runs that need a machine with an NVIDIA GPU, which `make gpu-all` performs in one command once there is one, and it is a release of the source on GitHub rather than a package.

## What we measured

Every number below is filled in by `switchyard report docs` from a saved result, never typed by hand, as in `docs/writeup.md`, which says how each was measured, with its interval and the hardware it ran on.

| What we measured | Result |
|---|---|
| Latency the gateway adds to a routed request over calling the model directly (E1) | {{e1.metrics.points.routed.c1.added_p50_ms.median:.2f}} ms at the median with one request in flight, and {{e1.metrics.points.routed.c64.added_p50_ms.median:.0f}} ms with {{e1.metrics.points.routed.c64.concurrency}} in flight, on one laptop |
| Requests meeting their latency targets at twice what the local GPU can serve, in simulation (E8) | {{e8.metrics.rows.utility_congestion.load200.met_targets_share:pct2}} when the router spills to hosted APIs with a congestion price, against {{e8.metrics.rows.local_first.load200.met_targets_share:pct2}} when everything stays local |
| Requests that reach the model byte for byte the same routed and pinned, when an app allows one model | {{parity.metrics.identical}} of {{parity.metrics.requests}}, across {{parity.metrics.cases}} cases on the Anthropic and OpenAI-compatible adapters |
| Tasks solved on AgentLoop's hard tier, a returns desk of dozens of tool calls, by the cheapest model against a strong one | {{agentloop.anthropic-claude-haiku-5-5-hard-20261211T103822Z.metrics.passed}} of {{derived.agentloop.anthropic-claude-haiku-5-5-hard-20261211T103822Z.tasks}} for Claude Haiku 5.5 against {{agentloop.anthropic-claude-sonnet-5-5-hard-20261211T110025Z.metrics.passed}} of {{derived.agentloop.anthropic-claude-sonnet-5-5-hard-20261211T110025Z.tasks}} for Claude Sonnet 5.5 |
| Share of the quality gap between a cheap and a strong model that the best learned router recovers, which is APGR | {{bootstrap.reports.mlp.apgr.0:.2f}}, with a 95% interval of {{bootstrap.reports.mlp.apgr.1:.2f}} to {{bootstrap.reports.mlp.apgr.2:.2f}}, against {{bootstrap.reports.prior.apgr.0:.2f}} for the catalog prior |

## What did not work

Routing did not protect quality on the hard tier of AgentLoop. When it first ran there, every routed arm sent each call to Claude Haiku 5.5 and solved fewer of the {{e7-m23.metrics.tasks}} tasks than always using Claude Fable 5.2, which solved {{e7-m23.metrics.arms.always_frontier.passed}}, while the cascade's checks, which read only the structure of an answer, caught too few of the steps that led to a failed task. The learned routers did not earn their place either, because the best of them, `mf`, would have saved {{bootstrap-unseen-limit.gate.savings_at_app_lambda.0:cents2}} cents a request but lost {{bootstrap-unseen-limit.gate.quality_change_at_app_lambda.0:negpts1}} points of quality, so the gate kept the prior that labels teach. The judge, which is the model that grades answers, agreed with a second model's review of {{model-review.report_rubric_v3.judge.answers}} agent answers on {{derived.review.report_rubric_v3.agreed}} of them, but with a Cohen's kappa of only {{model-review.report_rubric_v3.judge.kappa:.2f}}, because the review accepted nearly every answer, and it was checked against a model rather than a person. In simulation, plain greedy with the same nightly updates had less regret than the Thompson-sampling bandit, at {{bandit.sweep.eps_0.epsilon_greedy_mean_regret:.0f}} against {{bandit.sweep.eps_0.lin_ts_mean_regret:.0f}}. Nothing was measured on an NVIDIA GPU, so local serving, quantization, speculative decoding, self-hosting and the specialist of M17 have passed only dry runs against the fake server.

## How to run it

A laptop with uv and nothing else is enough, because two fake models stand in for real ones, so no key and no GPU is needed. `make setup` installs everything, `make smoke` runs the real OpenAI SDK and Pydantic AI against a gateway and two fake backends, `scripts/demo.sh` sends a pinned and a routed request and explains the router's choice, and `make eval-smoke` scores both fakes on a small suite.

```bash
git clone https://github.com/dunkhong3/switchyard && cd switchyard
make setup
make smoke
bash scripts/demo.sh
make eval-smoke
```

With real keys in `.env`, `switchyard config init` writes `config/switchyard.yaml` for the machine, `make serve` starts the gateway on `http://127.0.0.1:8088`, and any OpenAI or Anthropic client works by changing its base URL and asking for `switchyard/auto`. On a machine with an NVIDIA GPU, `make gpu-all` runs the experiments that need one and trains the specialist, as `docs/gpu-runbook.md` walks through, and `docs/writeup.md`, `docs/guide.md` and `docs/results.md` hold the rest.
