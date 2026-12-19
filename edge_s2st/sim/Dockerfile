# Simulation image: the dev image plus network tools (tc/netem, iptables, ip) and ALSA utilities.
FROM edge-s2st:dev
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends iproute2 iptables alsa-utils procps \
    && rm -rf /var/lib/apt/lists/*
