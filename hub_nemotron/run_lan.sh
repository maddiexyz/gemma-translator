#!/usr/bin/env bash
# Start the hub with the web app reachable from other devices on the local network.
#   bash hub_nemotron/run_lan.sh [hub LAN IP]
# The IP (detected if omitted) goes into the HTTPS certificate. Only the web ports are
# published; add -p 9001:9001 -p 9002:9002 -p 9003:9003 for send_audio.py / listen.py.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
IP="${1:-}"
if [ -z "$IP" ]; then
  if command -v powershell >/dev/null 2>&1; then
    IP=$(powershell -NoProfile -Command "(Get-NetIPAddress -AddressFamily IPv4 | Where-Object { \$_.PrefixOrigin -in 'Dhcp','Manual' -and \$_.IPAddress -notlike '169.*' -and \$_.InterfaceAlias -notmatch 'vEthernet|WSL|Loopback' } | Select-Object -First 1).IPAddress" | tr -d '\r')
  else
    IP=$(hostname -I 2>/dev/null | awk '{print $1}')
  fi
fi
if command -v cygpath >/dev/null 2>&1; then
  export MSYS_NO_PATHCONV=1
  H="$(cygpath -m "$HERE")"
else
  H="$HERE"
fi
mkdir -p "$HERE/logs" "$HERE/certs"
docker rm -f hub-nemotron >/dev/null 2>&1 || true
docker run -d --name hub-nemotron --restart unless-stopped \
  --cpuset-cpus="0,2,4,6" --memory=6g --memory-swap=6g \
  -p 8080:8080 -p 8443:8443 \
  --env-file "$H/hub.env" -e WEB_CERT_HOSTS="$IP" \
  -v "$H/models:/models:ro" -v "$H/logs:/logs" -v "$H/certs:/certs" \
  hub-nemotron:latest >/dev/null
echo "Starting (models load in about 30-60 s). Watch: docker logs -f hub-nemotron"
echo "  Listeners:  http://$IP:8080/listen   (or https://$IP:8443/listen)"
echo "  Speaker:    https://$IP:8443/speak   (accept the certificate warning once)"
echo "  Speaker code: shown in the log line 'READY: web app ...' unless WEB_SPEAKER_CODE is set in hub.env"
