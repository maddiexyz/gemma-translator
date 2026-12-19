#!/usr/bin/env bash
# Stage 3: network faults. 10 mock nodes (one per language), replayed hub, 180 s slices.
#   NODE_LOSS  independent random receive loss per node (iptables statistic) - a weak or obstructed station
#   HUB_NETEM  netem on the hub's egress (shared medium): burst loss (Gilbert-Elliott), delay/jitter,
#              DTIM-like buffering (0-204 ms uniform), basic-rate limit
#   REPEATS / NACK  the reliability layer on or off
set -u
cd "$(dirname "$0")/.."
export DUR_S=180 START_S=300
run() { env "$@" bash sim/run_net.sh $TAG 10 ${MODE:-mcast}; }
TAG=net_clean                     run REPEATS=3 NACK=1
TAG=net_loss01                    run NODE_LOSS=0.01
TAG=net_loss05                    run NODE_LOSS=0.05
TAG=net_loss10                    run NODE_LOSS=0.10
TAG=net_loss20                    run NODE_LOSS=0.20
TAG=net_burst                     run HUB_NETEM="loss gemodel 2% 30% 70% 0.1%"
TAG=net_jitter_loss02             run HUB_NETEM="delay 50ms 30ms" NODE_LOSS=0.02
TAG=net_dtim_loss05               run HUB_NETEM="delay 102ms 102ms" NODE_LOSS=0.05
TAG=net_rate1mbit_loss05          run HUB_NETEM="rate 1mbit" NODE_LOSS=0.05
TAG=net_loss05_norel              run NODE_LOSS=0.05 REPEATS=1 NACK=0
TAG=net_loss05_repeats_only       run NODE_LOSS=0.05 REPEATS=3 NACK=0
TAG=net_loss05_nack_only          run NODE_LOSS=0.05 REPEATS=1 NACK=1
TAG=net_loss20_nack_only          run NODE_LOSS=0.20 REPEATS=1 NACK=1
TAG=net_ucast_loss05 MODE=ucast   run NODE_LOSS=0.05
echo "stage3 done"
