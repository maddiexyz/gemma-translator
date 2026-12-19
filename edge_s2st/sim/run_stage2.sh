#!/usr/bin/env bash
# Stage 2: hub at 8 GB (one loop, same 3 real nodes), then scale: 1/5/10/30 mock nodes x mcast/ucast.
set -u
cd "$(dirname "$0")/.."
HUB_MEM=8g NODE_DUR=1020 bash sim/run_stage1.sh stage2_hub8g 1
python sim/analyze_run.py results/sim/stage2_hub8g --config '{"kind":"stage2_hub8g","hub_mem":"8g","hub_cpus":"0,2,4,6 (4 physical cores)","hub_config":"sim/hub_pi5.json","loops":1,"node_mem":"600m","net_mode":"mcast","netem":"none"}' > results/sim/stage2_hub8g/analyze.txt 2>&1
for mode in mcast ucast; do
  for n in 1 5 10 30; do
    bash sim/run_net.sh scale_${mode}_n$n $n $mode
  done
done
echo "stage2 done"
