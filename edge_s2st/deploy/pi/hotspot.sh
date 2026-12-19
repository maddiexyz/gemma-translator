#!/usr/bin/env bash
# Create or update the device's own Wi-Fi access point with NetworkManager
# (Raspberry Pi OS Bookworm/Trixie). Run as root:  sudo ./hotspot.sh --country XX [options]
#
#   --ssid NAME          network name (default S2ST-Translate)
#   --password PASS      WPA2-PSK passphrase, 8..63 characters (required unless --open)
#   --open               no password (anyone in range can join and listen)
#   --country XX         ISO 3166-1 alpha-2 regulatory domain, e.g. IN, BT, NP, GB, US (required)
#   --band 5|2.4         5 GHz (default) or 2.4 GHz, see "Band" below
#   --channel N          default 36 on 5 GHz (non-DFS), 6 on 2.4 GHz
#   --ifname IF          radio interface (default wlan0 = onboard; e.g. wlan1 for a USB adapter)
#   --address A/P        AP address (default 10.42.0.1/24; NetworkManager "shared" = DHCP + DNS)
#   --no-captive-dns     do not make every host name resolve to the device
#   --rto-min MS         device-side TCP tweak: route option rto_min on the AP subnet, e.g. 20
#                        (Linux default minimum RTO is 200 ms; a lost Wi-Fi segment then stalls
#                        audio for >= 200 ms + 2 x RTT). Off by default.
#   --no-pmf             disable 802.11w PMF (only if a phone fails to associate)
#   --minimal-fw         onboard CYW43455 only: switch to the "minimal" firmware, see below
#   --qr                 print the Wi-Fi join QR code and the URL QR code in the terminal
#   --status             show the current state; --down  stop the access point
#
# Facts behind the choices (sources in edge_s2st/research/net_audio.md, .verify.md):
#   * Client limit of the onboard radio (CYW43455, brcmfmac): new clients failed once there were
#     more than 8 with the default firmware (measured on a Pi 5, Qiita 2026-04-29). The
#     "minimal" firmware is expected to allow up to 19 (RaspAP FAQ; not measured on a Pi 5) and
#     removes 802.11k/v/r, DFS radar, ACS and swdiv. hostapd/NM settings do not raise the limit.
#     For ~50 listeners use an AP-class radio: USB MT7612U (mt76x2u driver: 128 station slots),
#     or an external MT7981/MT7986 router (mt7915 family, ~522 slots) cabled to the Pi.
#     MT7921AU/MT7925U adapters allow at most 13 stations; Intel cards do not do 5 GHz AP mode.
#   * Band: both bands share the same firmware client limit. 5 GHz: less interference, use a
#     non-DFS channel 36-48 (the minimal firmware has no DFS/ACS). 2.4 GHz: longer range and
#     every phone supports it, but crowded. Delivery is per-listener unicast either way (phone
#     browsers cannot receive multicast).
#   * Run the onboard radio as AP only: AP + client concurrency must share one channel and has
#     a firmware-crash report on Trixie (raspberrypi/linux #7092).
set -euo pipefail

SSID="S2ST-Translate"; PASS=""; OPEN=0; COUNTRY=""; BAND=5; CHANNEL=""; IFNAME=wlan0
ADDR="10.42.0.1/24"; CAPTIVE=1; RTO=""; NOPMF=0; MINFW=0; QR=0; ACTION=up
CON=s2st-ap
usage() { sed -n '2,38p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --ssid) SSID="$2"; shift 2 ;;
    --password) PASS="$2"; shift 2 ;;
    --open) OPEN=1; shift ;;
    --country) COUNTRY="$(echo "$2" | tr '[:lower:]' '[:upper:]')"; shift 2 ;;
    --band) BAND="$2"; shift 2 ;;
    --channel) CHANNEL="$2"; shift 2 ;;
    --ifname) IFNAME="$2"; shift 2 ;;
    --address) ADDR="$2"; shift 2 ;;
    --no-captive-dns) CAPTIVE=0; shift ;;
    --rto-min) RTO="${2%ms}"; shift 2 ;;
    --no-pmf) NOPMF=1; shift ;;
    --minimal-fw) MINFW=1; shift ;;
    --qr) QR=1; shift ;;
    --status) ACTION=status; shift ;;
    --down) ACTION=down; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done
[ "$(id -u)" = 0 ] || { echo "run as root: sudo $0 ..." >&2; exit 1; }
command -v nmcli >/dev/null || { echo "NetworkManager (nmcli) is required" >&2; exit 1; }
IP="${ADDR%/*}"

if [ "$ACTION" = status ]; then
  nmcli -f GENERAL.STATE,GENERAL.CONNECTION device show "$IFNAME" || true
  nmcli -f 802-11-wireless.ssid,802-11-wireless.band,802-11-wireless.channel,ipv4.addresses connection show "$CON" 2>/dev/null || echo "no connection $CON"
  iw dev "$IFNAME" info 2>/dev/null | sed -n '1,12p' || true
  echo "associated stations: $(iw dev "$IFNAME" station dump 2>/dev/null | grep -c '^Station' || echo 0)"
  exit 0
fi
if [ "$ACTION" = down ]; then
  nmcli connection down "$CON" || true
  exit 0
fi

[ -n "$COUNTRY" ] || { echo "--country XX is required (regulatory domain)" >&2; exit 2; }
if [ "$OPEN" = 0 ]; then
  n=${#PASS}
  [ "$n" -ge 8 ] && [ "$n" -le 63 ] || { echo "--password must be 8..63 characters (or use --open)" >&2; exit 2; }
fi
case "$BAND" in
  5) NMBAND="a"; CHANNEL="${CHANNEL:-36}" ;;
  2.4) NMBAND="bg"; CHANNEL="${CHANNEL:-6}" ;;
  *) echo "--band must be 5 or 2.4" >&2; exit 2 ;;
esac

# ---------------------------------------------------------------- regulatory domain
if command -v raspi-config >/dev/null; then
  raspi-config nonint do_wifi_country "$COUNTRY" || echo "raspi-config could not set the country" >&2
fi
iw reg set "$COUNTRY" 2>/dev/null || true
echo "options cfg80211 ieee80211_regdom=$COUNTRY" > /etc/modprobe.d/s2st-regdom.conf
rfkill unblock wifi 2>/dev/null || true

# ---------------------------------------------------------------- optional: minimal firmware
if [ "$MINFW" = 1 ]; then
  ALT=cyfmac43455-sdio.bin
  MIN="$(update-alternatives --list "$ALT" 2>/dev/null | grep -i minimal | head -1 || true)"
  if [ -n "$MIN" ]; then
    update-alternatives --set "$ALT" "$MIN"
    echo "firmware set to $MIN (takes effect after a reboot). It removes DFS/ACS: keep a fixed"
    echo "non-DFS channel. One report says it cannot join other access points on a Pi 5 (client"
    echo "mode); that does not matter for an AP-only device."
  else
    echo "no 'minimal' alternative for $ALT found (update-alternatives --list $ALT)" >&2
  fi
fi

# ---------------------------------------------------------------- captive-portal DNS
# NetworkManager starts dnsmasq for "shared" connections with --conf-dir pointing here, but only
# if the directory exists (checked in NM 1.42.4 / 1.52.0 sources). Every A query is answered
# with the device address, so http://anything/ and the phones' connectivity probes reach the
# web server, which redirects them to the listener page (S2ST_CAPTIVE=portal) or answers them
# (S2ST_CAPTIVE=quiet). HTTPS probes get a refused connection (nothing listens on 443).
mkdir -p /etc/NetworkManager/dnsmasq-shared.d
CONF=/etc/NetworkManager/dnsmasq-shared.d/s2st-captive.conf
if [ "$CAPTIVE" = 1 ]; then
  cat > "$CONF" <<EOF
# written by edge_s2st deploy/pi/hotspot.sh
address=/#/$IP
EOF
else
  rm -f "$CONF"
fi

# ---------------------------------------------------------------- optional: rto_min on the AP subnet
DISP=/etc/NetworkManager/dispatcher.d/90-s2st-rto-min
if [ -n "$RTO" ]; then
  NET="$(python3 -c "import ipaddress,sys; print(ipaddress.ip_interface(sys.argv[1]).network)" "$ADDR")"
  cat > "$DISP" <<EOF
#!/bin/sh
# written by edge_s2st deploy/pi/hotspot.sh: lower TCP's minimum retransmission timeout towards
# the listeners (default 200 ms) so a lost segment stalls the audio less.
[ "\$1" = "$IFNAME" ] && [ "\$2" = "up" ] || exit 0
ip route replace $NET dev $IFNAME proto kernel scope link src $IP rto_min ${RTO}ms
EOF
  chmod 0755 "$DISP"
else
  rm -f "$DISP"
fi

# ---------------------------------------------------------------- the access point
if grep -qx -- "$CON" <<< "$(nmcli -t -f NAME connection show)"; then
  nmcli connection modify "$CON" connection.interface-name "$IFNAME" 802-11-wireless.ssid "$SSID"
else
  nmcli connection add type wifi ifname "$IFNAME" con-name "$CON" autoconnect yes ssid "$SSID"
fi
nmcli connection modify "$CON" \
  connection.autoconnect yes connection.autoconnect-priority 100 \
  802-11-wireless.mode ap 802-11-wireless.band "$NMBAND" 802-11-wireless.channel "$CHANNEL" \
  802-11-wireless.powersave 2 \
  ipv4.method shared ipv4.addresses "$ADDR" ipv6.method disabled
# listeners never need to reach each other; NetworkManager >= 1.28 property (enforcement by the
# radio driver was not verified)
nmcli connection modify "$CON" 802-11-wireless.ap-isolation 1 2>/dev/null \
  || echo "note: this NetworkManager has no ap-isolation property" >&2
if [ "$OPEN" = 1 ]; then
  nmcli connection modify "$CON" remove 802-11-wireless-security 2>/dev/null || true
else
  nmcli connection modify "$CON" wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$PASS" \
    wifi-sec.proto rsn wifi-sec.pairwise ccmp wifi-sec.group ccmp
  if [ "$NOPMF" = 1 ]; then
    nmcli connection modify "$CON" wifi-sec.pmf 1
  fi
fi
nmcli connection up "$CON"

# ---------------------------------------------------------------- summary
URL="http://$IP/"
echo
echo "Access point '$SSID' on $IFNAME, ${BAND} GHz channel $CHANNEL, country $COUNTRY"
echo "Listener page: $URL   (status: ${URL}status)"
DRV="$(basename "$(readlink -f "/sys/class/net/$IFNAME/device/driver" 2>/dev/null)" 2>/dev/null || true)"
case "$DRV" in
  brcmfmac) echo "Radio: onboard CYW43455 (brcmfmac). Expect about 8 phones with the default firmware"
            echo "(about 19 expected with --minimal-fw). For more listeners add an AP-class radio." ;;
  "") ;;
  *) echo "Radio driver: $DRV" ;;
esac
if [ "$QR" = 1 ] && command -v qrencode >/dev/null; then
  esc() { printf '%s' "$1" | sed -e 's/[\\;,:"]/\\&/g'; }
  if [ "$OPEN" = 1 ]; then W="WIFI:T:nopass;S:$(esc "$SSID");;"; else W="WIFI:T:WPA;S:$(esc "$SSID");P:$(esc "$PASS");;"; fi
  mkdir -p /var/lib/s2st
  qrencode -o /var/lib/s2st/qr-wifi.png -s 10 "$W"
  qrencode -o /var/lib/s2st/qr-url.png -s 10 "$URL"
  echo "1) join the Wi-Fi:"; qrencode -t ansiutf8 "$W"
  echo "2) open the page:";  qrencode -t ansiutf8 "$URL"
  echo "PNG copies: /var/lib/s2st/qr-wifi.png /var/lib/s2st/qr-url.png (print them)"
fi
