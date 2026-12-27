#!/bin/bash
# Deploy the round-2 listening test (12-16) next to round 1 on mp510: container p2g_listen_r2 (port 8092, data in
# ~/p2g_listen_r2/data, its own admin key) at https://scf1030.asuscomm.com:18082/r2/ through the same Caddy. Round-1
# site and responses are not touched. The withdrawn /fix/ survey (0 responses) is stopped and redirected to /r2/.
# Needs <R2DIR>/site (manifest.json + audio/) and <R2DIR>/private/key_round2.json from build_round2.py.
set -e
cd "$(dirname "$0")"
HOST=${HOST:-mp510}
R2DIR=${R2DIR:?path to the built ls_round2 directory}
ssh $HOST 'mkdir -p ~/p2g_listen_r2/data ~/p2g_listen_r2/site'
COPYFILE_DISABLE=1 tar cf - server.py | ssh $HOST 'cd ~/p2g_listen_r2 && tar xf -'
COPYFILE_DISABLE=1 tar cf - -C site_round2 app.js index.html style.css | ssh $HOST 'cd ~/p2g_listen_r2/site && tar xf -'
COPYFILE_DISABLE=1 tar cf - -C "$R2DIR/site" manifest.json audio | ssh $HOST 'cd ~/p2g_listen_r2/site && tar xf -'
cat "$R2DIR/private/key_round2.json" | ssh $HOST 'cat > ~/p2g_listen_r2/key.json'
scp -q Caddyfile $HOST:p2g_listen/Caddyfile.new
ssh $HOST 'set -e
  docker rm -f p2g_listen_r2 >/dev/null 2>&1 || true
  docker run -d --name p2g_listen_r2 --restart unless-stopped --network p2g_net -v $HOME/p2g_listen_r2:/app -w /app \
    python:3.11-slim python -u server.py --port 8092 --site site --data data --key key.json >/dev/null
  cd ~/p2g_listen && cp Caddyfile Caddyfile.bak2 && cat Caddyfile.new > Caddyfile && rm Caddyfile.new
  docker exec p2g_caddy caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile
  docker stop p2g_listen_fix >/dev/null 2>&1 || true
  sleep 2; docker logs p2g_listen_r2 | tail -1'
