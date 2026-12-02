# The gateway's image for the compose stack in deploy/compose.yaml, which
# runs `switchyard serve` with the locked dependencies and no dev tools.
# Both base images are pinned by digest, so a rebuild starts from the same
# bytes, and .dockerignore keeps .env and every local run's files out.
FROM ghcr.io/astral-sh/uv:0.11.16@sha256:440fd6477af86a2f1b38080c539f1672cd22acb1b1a47e321dba5158ab08864d AS uv

FROM python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH=/app/.venv/bin:$PATH
WORKDIR /app
# Dependencies first, so a change to the code alone reuses this layer.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
COPY catalog ./catalog
COPY config ./config
COPY tests/fixtures/fake_profiles ./tests/fixtures/fake_profiles
RUN useradd --create-home --uid 10001 switchyard \
    && mkdir -p var/logs var/cache \
    && chown -R switchyard var
USER switchyard
ENTRYPOINT ["switchyard"]
CMD ["serve", "--config", "config/switchyard.example.yaml"]
