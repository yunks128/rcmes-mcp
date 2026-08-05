#!/usr/bin/env bash
# Bring up a self-contained local RCMES + MMGIS stack for filming the demo.
#
# Everything runs on this machine, so the GeoTIFF the app exports is reachable
# by the local TiTiler — which is the thing that breaks if the app is local but
# MMGIS is remote (the remote TiTiler resolves "localhost" to itself and the
# pushed layer renders nothing).
#
#   ./docs/start_local_demo.sh          bring up, configure basemap, health-check
#   ./docs/start_local_demo.sh --down   stop the stack
#   ./docs/start_local_demo.sh --logs   tail the app logs
set -euo pipefail
cd "$(dirname "$0")/.."

APP=http://localhost:8502   # compose publishes RCMES_PORT (default 8502)
MMGIS=http://localhost:2888/mmgis

need() { command -v "$1" >/dev/null || { echo "missing: $1"; exit 1; }; }

case "${1:-}" in
  --down) docker compose down; echo "stack stopped"; exit 0 ;;
  --logs) docker compose logs -f rcmes-mcp; exit 0 ;;
esac

echo "==> Preflight"
need docker
docker info >/dev/null 2>&1 || {
  echo "    Docker daemon is not running. Open Docker Desktop, wait for it to"
  echo "    finish starting, then re-run this script."
  exit 1
}
[[ -f .env ]] || {
  echo "    No .env found. Copy .env.example to .env and fill in at least:"
  echo "      AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT"
  echo "    (.env is gitignored, line 99.)"
  exit 1
}
# Either provider is enough: the chat endpoint uses Azure when it is
# configured and falls back to Gemini otherwise.
if grep -qE "^AZURE_OPENAI_ENDPOINT=.+" .env && grep -qE "^AZURE_OPENAI_API_KEY=.+" .env; then
  provider="Azure OpenAI"
elif grep -qE "^(GEMINI|GOOGLE)_API_KEY=.+" .env; then
  provider="Gemini"
else
  echo "    .env has no usable LLM credential."
  echo "    Set AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY, or GEMINI_API_KEY."
  exit 1
fi
echo "    docker ok, .env ok (LLM: $provider)"

echo "==> Starting stack (db, titiler, mmgis, rcmes-mcp)"
docker compose up -d --build

echo "==> Waiting for services"
wait_for() {  # name url timeout
  for i in $(seq 1 "$3"); do
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 4 "$2" || true)
    [[ "$code" =~ ^(200|30[0-9])$ ]] && { echo "    $1 up (${i}s)"; return 0; }
    sleep 1
  done
  echo "    $1 DID NOT COME UP — docker compose logs $1"
  return 1
}
# db speaks postgres, not HTTP — check it with pg_isready instead.
for i in $(seq 1 60); do
  docker compose exec -T db pg_isready -U "${DB_USER:-mmgis}" >/dev/null 2>&1 \
    && { echo "    db up (${i}s)"; break; }
  sleep 1
done
wait_for mmgis   "$MMGIS/"      90
wait_for titiler http://localhost:8080/healthz 60 || \
  wait_for titiler http://localhost:8080 60
wait_for app     "$APP"         90

echo "==> Ensuring an MMGIS API token exists"
# With AUTH=none, MMGIS ignores MMGIS_SETUP_SUPERADMIN_TOKEN and provisions no
# user or token — yet /api/configure/* still requires one, so mission creation
# is impossible until a long-term token is inserted directly.
TOKEN=$(grep -E "^MMGIS_API_TOKEN=" .env | cut -d= -f2-)
TOKEN=${TOKEN:-rcmes-dev-token}
# MMGIS resolves a long-term token to the user that created it and reads that
# user's permission bits. A token with a NULL created_by_user_id is rejected as
# "Unauthorized Token!" even when the row exists, so the admin user must come
# first. period must be 'never', not 'infinity'. Both values match a known-good
# working instance. The password column is NOT NULL but unused when AUTH=none.
docker compose exec -T db psql -U "${DB_USER:-mmgis}" -d "${DB_NAME:-mmgis}" -c \
  "INSERT INTO users (username, password, permission, \"createdAt\", \"updatedAt\")
   SELECT 'admin', 'unused-auth-none', '111', NOW(), NOW()
   WHERE NOT EXISTS (SELECT 1 FROM users WHERE username = 'admin');
   INSERT INTO long_term_tokens (token, period, created_by_user_id, \"createdAt\", \"updatedAt\")
   SELECT '$TOKEN', 'never', (SELECT id FROM users WHERE username='admin'), NOW(), NOW()
   WHERE NOT EXISTS (SELECT 1 FROM long_term_tokens WHERE token = '$TOKEN');
   UPDATE long_term_tokens SET period='never',
     created_by_user_id=(SELECT id FROM users WHERE username='admin')
   WHERE token='$TOKEN';" \
  >/dev/null 2>&1 && echo "    token ready" || echo "    could not provision token (is db up?)"

echo "==> Seeding the MMGIS mission"
# init_mmgis.py defaults MMGIS_URL to the bare origin, but MMGIS serves under
# ROOT_PATH=/mmgis, so it 404s unless the prefix is supplied. It also uses
# /configure/add, which requires SuperAdmin; /configure/upsert creates the
# mission just as well with an ordinary admin token, and the basemap step below
# performs that upsert. Run init for its other setup, ignoring the add failure.
MMGIS_URL="$MMGIS" MMGIS_API_TOKEN="$TOKEN" python3 scripts/init_mmgis.py >/dev/null 2>&1 || true

echo "==> Applying the NASA GIBS basemap"
# Same fix as the remote host: the mission renders in EPSG:4326, so the basemap
# must serve EPSG:4326 tiles. GIBS does; OpenStreetMap (Web Mercator) does not.
# Creates the mission if absent (upsert) and installs the GIBS basemap.
MMGIS_EXTERNAL_URL="$MMGIS" MMGIS_MISSION=climate MMGIS_API_TOKEN="$TOKEN" \
  python3 docs/fix_mmgis_basemap.py || \
  echo "    basemap step failed — check that the mission exists, then re-run"

echo
echo "==> Ready"
echo "    App    : $APP"
echo "    MMGIS  : $MMGIS/?mission=climate"
echo "    Logs   : ./docs/start_local_demo.sh --logs"
echo "    Stop   : ./docs/start_local_demo.sh --down"
