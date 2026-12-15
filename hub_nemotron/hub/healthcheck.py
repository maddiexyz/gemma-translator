"""Docker HEALTHCHECK: healthy only when :9001, :9002 and :9003 all accept a
TCP connection. Each port opens only after its stage (and everything
upstream) has loaded and warmed up. The probe sends no data; the ASR ignores
connections that send nothing."""

import socket
import sys

for port in (9001, 9002, 9003):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    except OSError:
        sys.exit(1)
sys.exit(0)
