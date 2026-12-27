#!/bin/bash
# Deploy the talk demo page (report/talk/site) to mp510 at https://scf1030.asuscomm.com:18082/demo/:
# a static python:3.11-slim container p2g_demo (port 8093 on p2g_net) behind the listening test's Caddy.
set -e
cd "$(dirname "$0")"
HOST=${HOST:-mp510}
ssh $HOST 'rm -rf ~/p2g_demo/site && mkdir -p ~/p2g_demo/site'
COPYFILE_DISABLE=1 tar cf - -C site . | ssh $HOST 'cd ~/p2g_demo/site && tar xf -'
scp -q ../../listening_test/Caddyfile $HOST:p2g_listen/Caddyfile.new
ssh $HOST 'set -e
  docker rm -f p2g_demo >/dev/null 2>&1 || true
  docker run -d --name p2g_demo --restart unless-stopped --network p2g_net -v $HOME/p2g_demo/site:/site:ro -w /site \
    python:3.11-slim python -m http.server 8093 >/dev/null
  cd ~/p2g_listen && cp Caddyfile Caddyfile.bak3 && cat Caddyfile.new > Caddyfile && rm Caddyfile.new
  docker exec p2g_caddy caddy reload --config /etc/caddy/Caddyfile --adapter caddyfile'
