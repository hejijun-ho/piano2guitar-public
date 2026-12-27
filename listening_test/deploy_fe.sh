#!/bin/bash
# Deploy the front-end A/B survey (12-25) on mp510: container p2g_listen_fe (port 8094, data in ~/p2g_listen_fe/data)
# at https://scf1030.asuscomm.com:18082/fe/ through the same Caddy. Other tests are not touched.
# Needs <FEDIR>/site (manifest.json + audio/) and <FEDIR>/private/key_fe.json from build_fe_survey.py.
set -e
cd "$(dirname "$0")"
HOST=${HOST:-mp510}
FEDIR=${FEDIR:-fe_build}
ssh $HOST 'mkdir -p ~/p2g_listen_fe/data ~/p2g_listen_fe/site && rm -rf ~/p2g_listen_fe/site/audio'
COPYFILE_DISABLE=1 tar cf - server.py | ssh $HOST 'cd ~/p2g_listen_fe && tar xf -'
COPYFILE_DISABLE=1 tar cf - -C site_fe app.js index.html style.css | ssh $HOST 'cd ~/p2g_listen_fe/site && tar xf -'
COPYFILE_DISABLE=1 tar cf - -C "$FEDIR/site" manifest.json audio | ssh $HOST 'cd ~/p2g_listen_fe/site && tar xf -'
cat "$FEDIR/private/key_fe.json" | ssh $HOST 'cat > ~/p2g_listen_fe/key.json'
scp -q Caddyfile $HOST:p2g_listen/Caddyfile.new
ssh $HOST 'set -e
  docker rm -f p2g_listen_fe >/dev/null 2>&1 || true
  docker run -d --name p2g_listen_fe --restart unless-stopped --network p2g_net -v $HOME/p2g_listen_fe:/app -w /app \
    python:3.11-slim python -u server.py --port 8094 --site site --data data --key key.json >/dev/null
  cd ~/p2g_listen && cp Caddyfile Caddyfile.bak4 && cat Caddyfile.new > Caddyfile && rm Caddyfile.new
  docker exec p2g_caddy caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile'
