#!/bin/bash
# Deploy the correction survey (12-16) next to the round-1 test on mp510: a second server container (p2g_listen_fix,
# port 8091, data in ~/p2g_listen_fix/data, its own admin key) reached at https://scf1030.asuscomm.com:18082/fix/
# through the same Caddy (path route; no new router port needed). Round-1 site and responses are not touched.
# Needs ls_fix/site (manifest.json + audio/) and ls_fix/private/key_fix.json from build_fix.py, copied to FIXDIR.
set -e
cd "$(dirname "$0")"
HOST=${HOST:-mp510}
FIXDIR=${FIXDIR:?path to the built ls_fix directory}
ssh $HOST 'mkdir -p ~/p2g_listen_fix/data ~/p2g_listen_fix/site'
COPYFILE_DISABLE=1 tar cf - server.py | ssh $HOST 'cd ~/p2g_listen_fix && tar xf -'
COPYFILE_DISABLE=1 tar cf - -C site_fix app.js index.html style.css | ssh $HOST 'cd ~/p2g_listen_fix/site && tar xf -'
COPYFILE_DISABLE=1 tar cf - -C "$FIXDIR/site" manifest.json audio | ssh $HOST 'cd ~/p2g_listen_fix/site && tar xf -'
cat "$FIXDIR/private/key_fix.json" | ssh $HOST 'cat > ~/p2g_listen_fix/key.json'
scp -q Caddyfile $HOST:p2g_listen/Caddyfile.new
ssh $HOST 'set -e
  docker rm -f p2g_listen_fix >/dev/null 2>&1 || true
  docker run -d --name p2g_listen_fix --restart unless-stopped --network p2g_net -v $HOME/p2g_listen_fix:/app -w /app \
    python:3.11-slim python -u server.py --port 8091 --site site --data data --key key.json >/dev/null
  cd ~/p2g_listen && cp Caddyfile Caddyfile.bak && cat Caddyfile.new > Caddyfile && rm Caddyfile.new
  docker exec p2g_caddy caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile
  sleep 2; docker logs p2g_listen_fix | tail -1'
