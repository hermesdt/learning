#!/usr/bin/env bash
# Start Reef in the foreground.
#   ./serve.sh receipts fake   Level 1 in front of fake_upstream.py ($0, no key)
#   ./serve.sh receipts        Level 1 in front of the endpoint of .env
#   ./serve.sh gepa            Level 2: the GEPA deployment (needs Docker)
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
[ -x vendor/reef/.venv/bin/reef ] || { echo "Run ./setup.sh first" >&2; exit 1; }
if [ -f .env ]; then set -a; . ./.env; set +a; fi

# Reef starts the program `harbor` from the PATH: without this, every round fails with "Harbor did not start".
export PATH="$root/vendor/reef/.venv/bin:$PATH"

# A random service token, made once and readable only by you. lab.py reads the same file.
mkdir -p data
[ -s data/reef-token ] || (umask 077 && python3 -c 'import secrets; print(secrets.token_hex(32))' > data/reef-token)
REEF_TOKEN=$(cat data/reef-token)
export REEF_TOKEN

case "${1:-}" in
  receipts)
    mkdir -p runs/receipts
    cd runs/receipts   # Reef keeps its state in .reef/ of the directory where it starts
    if [ "${2:-}" = fake ]; then
      export REEF_UPSTREAM_URL=http://127.0.0.1:9911 REEF_UPSTREAM_API_KEY=not-a-key
    fi
    exec "$root/vendor/reef/.venv/bin/reef" serve \
      --inference.upstream-url "${REEF_UPSTREAM_URL:?set it in .env}"
    ;;
  gepa)
    : "${REEF_UPSTREAM_URL:?set it in .env}" "${GEPA_MODEL:?set it in .env}"
    docker info >/dev/null 2>&1 || { echo "Docker does not answer: start it, or give your user access to it" >&2; exit 1; }
    flags=()
    if [ "$(uname -s)" = Linux ]; then
      # Docker on Linux gives containers no host.docker.internal, and they cannot reach a Reef on 127.0.0.1.
      # The example's README changes the first two settings. The third has the same default name and is how the pi agent
      # in a task's container reaches its model.
      bridge=${DOCKER_BRIDGE_IP:-172.17.0.1}
      flags=(--reef.host 0.0.0.0 --reef.recipe-api-url "http://$bridge:8900" --evaluation.agent-host "$bridge")
      echo "Reef listens on every address of this host, port 8900: use it on a network you trust or behind a firewall." >&2
    fi
    cd vendor/reef     # the paths in the deployment file are relative to the checkout
    exec .venv/bin/reef serve -c recipes/gepa/examples/aime/serve.yaml ${flags[@]+"${flags[@]}"}
    ;;
  *) sed -n '2,5p' "$root/serve.sh" >&2; exit 2 ;;
esac
