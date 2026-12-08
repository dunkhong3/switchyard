# 0015. Routing choices the design left open

Date: 2026-11-30. Status: accepted.

## Context
Design section 7 fixes the routing pipeline, its reason codes and its policies, but building it in M5 raised questions it does not answer. Several inputs arrive in later milestones, which are the eval labels of M6, the learned predictors of M7, cascades in M8, the local cost and latency curves of M10 and M11, budgets and pacing in M12 and exploration in M15. The catalog also leaves some capabilities unknown, the task classifier needs training data before any public set is downloaded, and some requests should be explainable even when the router never ran.

## Decision
The cost weight λ of an app is its policy's `lambda.init` until the pacing controller of M12 moves it, and a local model's decision cost is zero until M10 prices its energy and congestion. Latency starts from the catalog's `latency_prior`, with 800 ms to the first token and 60 tokens per second when the catalog says nothing, 30 ms more for each request already waiting on a local backend, and a log-normal spread with σ of 0.5. The prior predictor gives each catalog prior the weight of four labels, so with no labels almost no model meets a floor of 0.85 on its lower bound and the router takes the best predicted quality and reports `floor_unmet`, which is the safe choice until evals exist. A capability the catalog leaves unknown never removes a candidate, because the catalog states the capabilities that matter and an unknown one would otherwise remove whole providers. The task classifier tries a client hint, then ordered rules, then a softmax regression trained on 88 prompts written by hand for this project, and an artifact trained with one embedder is never used with another, so the fastembed model is only downloaded once an artifact for it exists. Until their milestones, a cascade policy runs its steps as a plain fallback chain, a ladder ranks like economy and a bandit ranks like its base policy, and exploration is off with every propensity at 1. A routed plan falls back to the next two models of its policy's ranking. A pinned request gets a short trace with the policy 'pinned', and a request that no model can serve keeps its trace in the ledger while its error body carries only the reason for each model. The router and the Anthropic translator read tool arguments with one shared function, so they cannot disagree about which arguments are unusable.

## Consequences
Every request can be explained with `switchyard explain`, and every decision can be replayed from its trace and snapshot. Routing is conservative until labels arrive, which costs money but never quality, and the stand-ins for later policies keep the example config valid without pretending those policies work.

## Alternatives considered
Treating unknown capabilities as missing would be stricter, but it would remove every model whose catalog entry is incomplete, which today includes several API models. Downloading the embedder at startup would make the task model available sooner, but it would add a download to every first start and to CI.

## Later
A local model's decision cost stopped being zero in M13, which prices the GPU time a request needs, including the congestion price of its backend's queue (ADR 0023), and exploration arrived in M15 (ADR 0025).

On 2026-12-07 replaying long-horizon-agents' captured sessions showed that a pinned request skipped the router's privacy check along with the router, so a request marked private that named an API model was sent to it, and internal data could reach a provider its app did not allow. The `pinned` function now narrows a pinned request's backends by the same rule as that check, which keeps private data on local backends and internal data on local backends or the app's allowed providers, and refuses a model with none left (`src/switchyard/execution/routing.py`, lines 417–450).
