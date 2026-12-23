#!/usr/bin/env bash
# OPTIONAL, DEVICE-ONLY performance settings for the Raspberry Pi 5 that runs the edge S2ST hub.
# NEVER run this on a development PC or laptop. It refuses to run unless the board reports
# "Raspberry Pi 5" and you pass --i-am-on-the-pi. Nothing here is needed for correct operation.
#
#   --governor            oneshot unit: cpufreq governor "performance" on every boot (no clock
#                         ramp-up delay at the start of each utterance; more idle power)
#   --overclock MHZ       arm_freq=MHZ (2401..3000) in /boot/firmware/config.txt, takes effect
#                         after a reboot. 3000 is the firmware cap.
#   --over-voltage-delta UV   voltage offset in microvolts used with --overclock (default 50000)
#   --quiet-timers        disable apt-daily / apt-daily-upgrade / man-db timers (an offline
#                         device does not need them; they would compete for CPU during a talk)
#   --undo                remove everything this script added
#
# Read before overclocking (numbers from edge_s2st/research/pi5_hw.md):
#   * Cooling is mandatory: a bare board soft-throttles within 30 s of a 4-core load (2256 MHz
#     at 83.4 C); with the Active Cooler 2400 MHz holds at 60-71 C. The SoC limit is 85 C.
#   * Gains are limited: Raspberry Pi measured Geekbench 6 single-core +17% but multi-core only
#     +2% at 3.0 GHz; the LPDDR4X clock is fixed, so memory-bound work (autoregressive decoder
#     steps) barely improves; 4-thread LLM decode was +9% for +60% clock (1.5 -> 2.4 GHz).
#     Jeff Geerling: 3.0 GHz cost about 20% more power for about 10% speed-up.
#   * Power: use a 5 V / 5 A USB-PD supply; under-voltage throttling starts below ~4.63 V.
#   * Verify afterwards under full load: vcgencmd measure_temp; vcgencmd measure_clock arm;
#     vcgencmd get_throttled (0x0 = no throttling or under-voltage ever since boot).
set -euo pipefail

GOV=0; OC=""; OVD=50000; QUIET=0; UNDO=0; SURE=0
usage() { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --governor) GOV=1; shift ;;
    --overclock) OC="$2"; shift 2 ;;
    --over-voltage-delta) OVD="$2"; shift 2 ;;
    --quiet-timers) QUIET=1; shift ;;
    --undo) UNDO=1; shift ;;
    --i-am-on-the-pi) SURE=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done

MODEL="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || true)"
case "$MODEL" in
  *"Raspberry Pi 5"*) ;;
  *) echo "Refusing: this is not a Raspberry Pi 5 ('${MODEL:-unknown}'). These settings are for the device only." >&2; exit 1 ;;
esac
[ "$SURE" = 1 ] || { echo "Refusing without --i-am-on-the-pi (read the header of this script first)." >&2; exit 1; }
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }

CFG=/boot/firmware/config.txt
[ -f "$CFG" ] || CFG=/boot/config.txt
UNIT=/etc/systemd/system/s2st-cpufreq-performance.service
BEGIN="# >>> edge-s2st perf_optional.sh >>>"
END="# <<< edge-s2st perf_optional.sh <<<"

drop_block() { [ -f "$CFG" ] && sed -i "/^$BEGIN\$/,/^$END\$/d" "$CFG"; }

if [ "$UNDO" = 1 ]; then
  systemctl disable --now s2st-cpufreq-performance.service 2>/dev/null || true
  rm -f "$UNIT"; systemctl daemon-reload
  drop_block
  for t in apt-daily.timer apt-daily-upgrade.timer man-db.timer; do systemctl enable --now "$t" 2>/dev/null || true; done
  echo "undone (an overclock removal takes effect after a reboot)"
  exit 0
fi

if [ "$GOV" = 1 ]; then
  cat > "$UNIT" <<'EOF'
[Unit]
Description=edge-s2st: cpufreq governor performance (optional, perf_optional.sh)
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for g in /sys/devices/system/cpu/cpufreq/policy*/scaling_governor; do echo performance > "$g"; done'
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
  systemctl daemon-reload
  systemctl enable --now s2st-cpufreq-performance.service
  echo "governor: $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor)"
fi

if [ -n "$OC" ]; then
  case "$OC" in ''|*[!0-9]*) echo "--overclock needs MHz" >&2; exit 2 ;; esac
  [ "$OC" -gt 2400 ] && [ "$OC" -le 3000 ] || { echo "--overclock must be 2401..3000 MHz" >&2; exit 2; }
  if ! vcgencmd get_throttled >/dev/null 2>&1; then echo "vcgencmd not found; cannot check throttling" >&2; fi
  drop_block
  cat >> "$CFG" <<EOF
$BEGIN
[pi5]
arm_freq=$OC
over_voltage_delta=$OVD
[all]
$END
EOF
  echo "added arm_freq=$OC over_voltage_delta=$OVD to $CFG; reboot, then load the device fully"
  echo "for 10 minutes and check: vcgencmd measure_temp; vcgencmd get_throttled"
fi

if [ "$QUIET" = 1 ]; then
  for t in apt-daily.timer apt-daily-upgrade.timer man-db.timer; do systemctl disable --now "$t" 2>/dev/null || true; done
  echo "maintenance timers disabled"
fi
