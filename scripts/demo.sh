#!/usr/bin/env bash
# A five-minute tour of Switchyard on fake models, which needs no keys and no GPU.
#
# It serves the committed example config on its own port and with its own
# ledger under var/demo/, so it never touches a real gateway's data, creates a
# key it keeps in a file and never prints, sends a request pinned to a model
# and one the router decides, explains the routed decision, shows the request
# counter from /metrics, and stops the gateway again.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT=8099
BASE="http://127.0.0.1:${PORT}"
DEMO=var/demo
mkdir -p "$DEMO"
export SWITCHYARD__SERVER__PORT="$PORT"
export SWITCHYARD__STORAGE__DB_URL="sqlite+aiosqlite:///${DEMO}/switchyard.db"
export SWITCHYARD__STORAGE__NIGHTLY__ENABLED=false
export SWITCHYARD__ROUTER__EMBEDDER__MODEL=hash
export SWITCHYARD__TELEMETRY__LOGGING__FILE="${DEMO}/switchyard.log"
CONFIG=config/switchyard.example.yaml

step() { printf '\n== %s\n' "$1"; }

step "Creating a key for the demo, kept in ${DEMO}/demo.key"
rm -f "${DEMO}/demo.key"
uv run --quiet switchyard keys create --config "$CONFIG" --name demo --app default \
  --scope chat --scope feedback --output "${DEMO}/demo.key" > /dev/null
KEY_HEADER="authorization: Bearer $(cat "${DEMO}/demo.key")"

step "Starting the gateway on ${BASE} with the fake models"
uv run --quiet switchyard serve --config "$CONFIG" > "${DEMO}/serve.out" 2>&1 &
SERVER=$!
trap 'kill "$SERVER" 2> /dev/null || true; wait "$SERVER" 2> /dev/null || true' EXIT
for _ in $(seq 1 60); do
  curl -sf "${BASE}/healthz" > /dev/null && break
  sleep 0.5
done
curl -sf "${BASE}/healthz" > /dev/null || { echo "the gateway did not start, see ${DEMO}/serve.out"; exit 1; }

ask() {
  curl -s -D "${DEMO}/headers.txt" "${BASE}/v1/chat/completions" \
    -H "$KEY_HEADER" -H "content-type: application/json" -d "$1" > "${DEMO}/body.json"
  uv run --quiet python - "${DEMO}/headers.txt" "${DEMO}/body.json" <<'PY'
import json, sys
headers = {}
for line in open(sys.argv[1]):
    if ":" in line:
        name, value = line.split(":", 1)
        headers[name.strip().lower()] = value.strip()
body = json.load(open(sys.argv[2]))
answer = body["choices"][0]["message"].get("content") or ""
print(f"model {headers.get('x-switchyard-model')}, cost {headers.get('x-switchyard-cost-usd')} USD")
print(f"request {headers.get('x-switchyard-request-id')}")
print(f"answer: {answer[:120]}")
PY
}

step "A request pinned to fake/small"
ask '{"model": "fake/small", "messages": [{"role": "user", "content": "Extract the city: Ana flew to Lisbon."}]}'

step "A request the router decides, under the 'balanced' policy"
ask '{"model": "switchyard/auto", "messages": [{"role": "user", "content": "Prove that the square root of 2 is irrational."}]}'
ROUTED=$(grep -i '^x-switchyard-request-id' "${DEMO}/headers.txt" | cut -d' ' -f2 | tr -d '\r')

step "Why the router chose that model"
uv run --quiet switchyard explain --config "$CONFIG" "$ROUTED"

step "The request counter Prometheus would scrape"
curl -s "${BASE}/metrics" | grep '^switchyard_requests_total' || true

step "Done, and the gateway stops now"
