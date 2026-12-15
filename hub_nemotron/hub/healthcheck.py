"""Docker HEALTHCHECK: healthy only when :9001, :9002 and :9003 (and the web
app's HTTP/HTTPS ports, if enabled) all accept a TCP connection. Each port opens only after its stage (and everything
upstream) has loaded and warmed up. The probe sends no data; the ASR ignores
connections that send nothing."""

import os
import socket
import sys

web = [int(os.environ.get(k, d)) for k, d in (("WEB_HTTP_PORT", 8080), ("WEB_HTTPS_PORT", 8443))]
for port in [9001, 9002, 9003] + [p for p in web if p]:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    except OSError:
        sys.exit(1)
sys.exit(0)
