# 0002. Stack

Date: 2026-11-30. Status: accepted.

## Context
Design section 17.2 names the libraries we build on and asks M0 to pick the newest release of each that works with the others, lock them in `uv.lock`, and record the notable versions here, because a version bump in any of them can change behaviour we depend on.

## Decision
We build on Python 3.12, managed by uv, which is the tool that resolves, locks and installs our dependencies. The versions uv resolved on 2026-11-30 include Python 3.12.13, FastAPI 0.165.0 with uvicorn 0.55.0, httpx 0.29.0, Pydantic 2.14.4, SQLAlchemy 2.1.9 with Alembic 1.20.1, structlog 26.1.0, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, fastembed 0.9.1 on ONNX Runtime 1.32.0, tokenizers 0.23.3, transformers 5.24.1, tiktoken 0.14.0, datasets 5.2.0, Typer 0.29.3 and Rich 15.0.0. For development we use pytest 9.2.0, Hypothesis 6.170.26, ruff 0.17.6, pyright 1.1.414 and the real SDKs as test clients, openai 3.60.0 and anthropic 2.14.0. Everything else is pinned in `uv.lock`.

## Consequences
The stack matches what our agents already use, which keeps integration simple, and the lock makes every install repeatable. The SDKs move quickly, so the conformance suite pins them and an upgrade means re-running it. We revisit a choice when its library is abandoned.

## Alternatives considered
Poetry or plain pip could manage dependencies, but uv is much faster and also provides Python itself, which the design relies on. A heavier web framework would add little, because the gateway's work is mostly in its own code.
