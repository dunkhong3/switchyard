# Every target runs inside the project's uv environment. The test markers
# below are excluded from `make test` because they need a GPU, keys,
# Docker, llama.cpp or a long run (design section 20.1).
UV ?= uv
PYTEST_MARKERS = not gpu and not paid and not docker and not llamacpp and not slow and not flaky_quarantine
FAST_TESTS = $(wildcard tests/unit tests/property tests/contract tests/integration)

.PHONY: setup fmt lint type test test-all check serve smoke bench-overhead profile gpu-all gpu-all-dry eval-smoke reproduce docs demo-svg clean

setup:
	$(UV) sync
	git config core.hooksPath .githooks
	mkdir -p var/logs var/exports var/reports/daily results artifacts/routers
	$(UV) run --quiet python scripts/ensure_pepper.py

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run lint-imports
	git ls-files -z -- ':!uv.lock' ':!.secrets.baseline' | xargs -0 $(UV) run detect-secrets-hook --baseline .secrets.baseline

type:
	$(UV) run pyright

test:
	$(UV) run pytest $(FAST_TESTS) -m "$(PYTEST_MARKERS)" --cov=switchyard --cov-report=json --cov-report=term:skip-covered -q
	$(UV) run python scripts/coverage_gates.py coverage.json

test-all:
	$(UV) run python scripts/run_all_tests.py

check: lint type test

serve:
	$(UV) run switchyard serve --config config/switchyard.yaml

smoke:
	$(UV) run python scripts/smoke.py

bench-overhead:
	$(UV) run switchyard bench gateway

# Profiles a routed gateway under E1's load with pyinstrument, which uv adds for the run
# because it is not a dependency (ADR 0034), and LABEL names the summary it saves.
profile:
	$(UV) run --with pyinstrument switchyard bench profile --label $(or $(LABEL),now)

# The whole GPU run in one command on a machine with an NVIDIA GPU, which docs/gpu-runbook.md
# walks through (M26). PROFILE names the deploy profile and USD_PER_HOUR what the GPU costs.
gpu-all:
	$(UV) run switchyard bench gpu-all --profile $(or $(PROFILE),gpu-24g) --usd-per-hour $(or $(USD_PER_HOUR),1.20)

# The same pipeline against the fake server, which CI runs, and which installs and publishes nothing.
gpu-all-dry:
	$(UV) run switchyard bench gpu-all --dry-run

eval-smoke:
	$(UV) run switchyard eval smoke

reproduce:
	$(UV) run switchyard report reproduce

docs:
	$(UV) run switchyard report docs

# Records scripts/demo.sh on the fake models and renders it as the README's animated SVG,
# with termtosvg run through uvx, so nothing is installed (ADR 0031). Run it from a terminal,
# because termtosvg records through one and may record nothing when its output goes nowhere.
# tests/unit/test_demo_recording.py fails when the demo has changed since it was recorded.
demo-svg:
	mkdir -p var docs/assets
	uvx --python 3.11 termtosvg record var/demo.cast -c "bash scripts/demo.sh" -g 100x32
	uvx --python 3.11 termtosvg render var/demo.cast docs/assets/demo.svg -m 60 -M 2000

clean:
	rm -rf .pytest_cache .ruff_cache .hypothesis htmlcov dist build coverage.json coverage.xml .coverage .coverage.*
	find . -name __pycache__ -type d -not -path './.venv*' -prune -exec rm -rf {} +
