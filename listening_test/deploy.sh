#!/bin/bash
# Deploy the listening test to the home server (mp510 = 192.168.50.83): Python app + Caddy TLS front, both Docker,
# restart unless stopped. Router port forwarding:
#   bot      external 18082 -> 192.168.50.83:8082  (HTTPS; plain HTTP is redirected)  https://scf1030.asuscomm.com:18082/
#   bot-tls  external 443   -> 192.168.50.83:8443  (certificate issuance / renewal; also https://scf1030.asuscomm.com/)
# Responses stay in ~/p2g_listen/data/responses.jsonl (never overwritten by a redeploy); certificates in ~/p2g_listen/caddy.
set -e
cd "$(dirname "$0")"
HOST=${HOST:-mp510}
ssh $HOST 'mkdir -p ~/p2g_listen/data ~/p2g_listen/site ~/p2g_listen/caddy/data ~/p2g_listen/caddy/config'
COPYFILE_DISABLE=1 tar cf - server.py site Caddyfile private/key.json | ssh $HOST 'cd ~/p2g_listen && tar xf - 2>/dev/null; mv -f private/key.json key.json && rmdir private 2>/dev/null || true'
ssh $HOST 'set -e
  docker network inspect p2g_net >/dev/null 2>&1 || docker network create p2g_net >/dev/null
  docker rm -f p2g_listen p2g_caddy >/dev/null 2>&1 || true
  docker run -d --name p2g_listen --restart unless-stopped --network p2g_net -v $HOME/p2g_listen:/app -w /app \
    python:3.11-slim python -u server.py --port 8090 --site site --data data --key key.json >/dev/null
  docker run -d --name p2g_caddy --restart unless-stopped --network p2g_net -p 8082:8082 -p 8443:8443 \
    -v $HOME/p2g_listen/Caddyfile:/etc/caddy/Caddyfile:ro -v $HOME/p2g_listen/caddy/data:/data \
    -v $HOME/p2g_listen/caddy/config:/config caddy:2 >/dev/null
  sleep 3; docker logs p2g_listen | tail -1'
