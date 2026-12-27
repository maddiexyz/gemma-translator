"""Hub -> node text transport: one UDP multicast group per language, a control group with the
language map, and a reliability layer (sequence numbers, repeats, heartbeats, unicast repair).

Wire format: one JSON object per UDP datagram, UTF-8, compact separators, at most MAX_DGRAM bytes
(longer texts are split into fragments that share seq). Version 1:

  map   (control group, every MAP_EVERY s)
        {"v":1,"k":"map","ep":<hub epoch>,"t":<hub time>,"repair":[ip,port],"mode":"mcast"|"ucast",
         "langs":{"swh_Latn":["239.192.10.15",5415], ...}}
  seg   (language group)  {"v":1,"k":"seg","ep":..,"l":lang,"q":seq,"s":seg_id,"t":t_send,
         "e":t_src_end,"r":repeat_index,"f":[i,n],"x":text}
  hb    (language group, every HB_EVERY s)  {"v":1,"k":"hb","ep":..,"l":lang,"q":latest_seq,"t":..}
  nack  (node -> hub repair port, unicast)  {"v":1,"k":"nack","ep":..,"l":lang,"q":[seq,...],"n":node}
  rep   (hub -> node, unicast) = a seg with "k":"rep"
  sub   (node -> hub repair port, unicast keep-alive; also the subscription in ucast mode)
        {"v":1,"k":"sub","l":lang,"n":node,"t":..}

Reliability:
  * seq is per language and per hub epoch (hub start time); a node that sees a new epoch resets.
  * every seg is sent `repeats` times, `repeat_gap` s apart (time diversity against burst loss);
    receivers drop duplicates by (seq, fragment).
  * a heartbeat carries the latest seq, so a node notices a lost LAST segment even during silence.
  * a node that sees a gap (a later seq, or a heartbeat seq ahead of what it has) sends a NACK
    over unicast after `nack_delay` (so the scheduled repeats can arrive first), retries every
    `nack_retry` s, and gives up after `give_up` s; the hub answers from `history_s` of history.
  * delivery to the application is in seq order; a segment still missing after `give_up` is
    skipped (counted as lost) so speech never stalls behind one lost packet.
ucast mode (fallback when multicast does not work): nodes send `sub` every SUB_EVERY s to the
hub's repair port; the hub sends every seg/hb by unicast to each live subscriber of that language.
All unicast from the hub (ucast data, ucast map, repairs) leaves from the repair port, the address the
node sent to, so it also passes a NAT between them (e.g. a node in a Docker Desktop container).
"""
import collections
import json
import os
import select
import socket
import struct
import threading
import time

VERSION = 1
CONTROL = ("239.192.10.1", 5400)
REPAIR_PORT = 5399
MAX_DGRAM = 1200
MAP_EVERY, HB_EVERY, SUB_EVERY = 2.0, 1.0, 2.0
TARGETS = ["npi_Deva", "dzo_Tibt", "urd_Arab", "afr_Latn", "swh_Latn",
           "fra_Latn", "zsm_Latn", "mya_Mymr", "sin_Sinh", "vie_Latn"]

# Permanent per-language multicast addresses so listener nodes can hardcode their target
# channel regardless of which subset of languages the hub is currently broadcasting.
CANONICAL_GROUPS = {l: (f"239.192.10.{11 + i}", 5411 + i) for i, l in enumerate(TARGETS)}


def default_groups(langs=TARGETS):
    out = {}
    nxt = 11 + len(TARGETS)
    for l in langs:
        if l in CANONICAL_GROUPS:
            out[l] = CANONICAL_GROUPS[l]
        else:
            out[l] = (f"239.192.10.{nxt}", 5400 + nxt)
            nxt += 1
    return out


def enc(d):
    return json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def dec(b):
    return json.loads(b.decode("utf-8"))


def fragments(text, base, limit=MAX_DGRAM):
    """Split text so that each datagram (base fields + fragment) stays under limit bytes."""
    room = limit - len(enc(dict(base, x="", f=[0, 0]))) - 16
    out, cur = [], ""
    for ch in text:
        if len((cur + ch).encode("utf-8")) > room:
            out.append(cur)
            cur = ""
        cur += ch
    out.append(cur)
    return out


def mcast_rx_socket(group, port, iface="0.0.0.0"):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    except (AttributeError, OSError):
        pass
    s.bind(("", port))
    s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP,
                 struct.pack("4s4s", socket.inet_aton(group), socket.inet_aton(iface)))
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    return s


def tx_socket(ttl=1, iface=None):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, ttl)
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_LOOP, 0)
    if iface and iface not in ("0.0.0.0", "127.0.0.1"):
        try:
            s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(iface))
        except OSError:
            pass
    return s


# ------------------------------------------------------------------------------------------------
class HubNet:
    """The hub side. Implements the s2st.pipeline publisher interface (publish_text etc.), so it can
    be passed as Pipeline(publisher=HubNet(...)). Only final text goes on the air."""

    def __init__(self, langs=TARGETS, mode="mcast", repeats=3, repeat_gap=0.03, history_s=120.0,
                 advertise_ip=None, log=None, groups=None, bcast="text"):
        self.langs, self.mode, self.bcast = list(langs), mode, bcast
        self.groups = groups or default_groups(self.langs)
        self.repeats, self.repeat_gap, self.history_s = max(1, int(repeats)), float(repeat_gap), float(history_s)
        self.epoch = round(time.time(), 3)
        self.advertise_ip = advertise_ip or os.environ.get("HUB_IP") or socket.gethostbyname(socket.gethostname())
        self.log = log or (lambda **k: None)
        self.tx = tx_socket(iface=self.advertise_ip)
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except (AttributeError, OSError):
            pass
        self.rx.bind(("", REPAIR_PORT))
        self.seq = {l: 0 for l in self.langs}
        self.hist = {l: collections.OrderedDict() for l in self.langs}   # seq -> (t, [datagram dicts])
        self.subs = {l: {} for l in self.langs}                           # node -> (addr, last_seen)
        self.q = []                                                       # (due, lang, payload dict)
        self.cv = threading.Condition()
        self.stop_ev = threading.Event()
        self.stats = collections.Counter()
        self.max_backlog = 0
        self.cpu = {"send": 0.0, "repair": 0.0}
        self.threads = [threading.Thread(target=self._send_loop, daemon=True, name="hub-send"),
                        threading.Thread(target=self._repair_loop, daemon=True, name="hub-repair"),
                        threading.Thread(target=self._beacon_loop, daemon=True, name="hub-beacon")]

    def start(self):
        for t in self.threads:
            t.start()
        self.log(ev="net_start", mode=self.mode, bcast=self.bcast, epoch=self.epoch, repeats=self.repeats,
                 repeat_gap=self.repeat_gap, groups=self.groups, ip=self.advertise_ip)
        return self

    def close(self):
        self.stop_ev.set()
        with self.cv:
            self.cv.notify_all()
        for t in self.threads:
            if t.is_alive():
                t.join(timeout=1.5)
        for sock in (self.tx, self.rx):
            try:
                sock.close()
            except OSError:
                pass

    # --- pipeline publisher interface -----------------------------------------------------------
    def publish_text(self, lang, seg_id, text, final, t_src_end, now):
        if not final or lang not in self.seq:
            return
        with self.cv:
            self.seq[lang] += 1
            q = self.seq[lang]
            base = {"v": VERSION, "k": "seg", "ep": self.epoch, "l": lang, "q": q, "s": seg_id,
                    "e": t_src_end}
            parts = fragments(text, dict(base, t=0.0, r=0))
            dgrams = [dict(base, f=[i, len(parts)], x=p) for i, p in enumerate(parts)]
            t0 = time.time()
            self.hist[lang][q] = (t0, dgrams)
            while self.hist[lang] and t0 - next(iter(self.hist[lang].values()))[0] > self.history_s:
                self.hist[lang].popitem(last=False)
            for r in range(self.repeats):
                for d in dgrams:
                    self.q.append((t0 + r * self.repeat_gap, lang, dict(d, r=r)))
            self.q.sort(key=lambda x: x[0])
            self.max_backlog = max(self.max_backlog, len(self.q))
            self.stats["segs"] += 1
            self.cv.notify()
        self.log(ev="net_pub", lang=lang, seq=q, seg=seg_id, frags=len(dgrams), t=t0, t_src_end=t_src_end,
                 chars=len(text))

    def publish_audio(self, *a, **k):
        pass

    def publish_en(self, *a, **k):
        pass

    def audio_demand(self):
        return set()               # the hub never synthesizes

    def set_stats(self, *a, **k):
        pass

    # --- sending --------------------------------------------------------------------------------
    def _dests(self, lang):
        if self.mode == "mcast":
            return [self.groups[lang]]
        now = time.time()
        return [addr for addr, seen in self.subs[lang].values() if now - seen < 3 * SUB_EVERY]

    def _send(self, lang, d):
        b = enc(dict(d, t=time.time()))
        for dst in self._dests(lang):
            try:
                (self.tx if self.mode == "mcast" else self.rx).sendto(b, dst)
                self.stats["dgrams"] += 1
                self.stats["bytes"] += len(b)
            except OSError as e:
                self.stats["send_err"] += 1
                self.log(ev="net_send_err", error=repr(e))

    def _send_loop(self):
        while not self.stop_ev.is_set():
            with self.cv:
                while not self.q and not self.stop_ev.is_set():
                    self.cv.wait(0.5)
                if self.stop_ev.is_set():
                    return
                due, lang, d = self.q[0]
                wait = due - time.time()
                if wait > 0:
                    self.cv.wait(wait)
                    continue
                self.q.pop(0)
            c0 = time.thread_time()
            self._send(lang, d)
            self.cpu["send"] += time.thread_time() - c0

    def _beacon_loop(self):
        nxt_map = nxt_hb = 0.0
        while not self.stop_ev.wait(0.05):
            now = time.time()
            c0 = time.thread_time()
            if now >= nxt_map:
                m = {"v": VERSION, "k": "map", "ep": self.epoch, "t": now, "mode": self.mode,
                     "bcast": self.bcast, "repair": [self.advertise_ip, REPAIR_PORT],
                     "langs": {l: list(g) for l, g in self.groups.items()}}
                try:
                    self.tx.sendto(enc(m), CONTROL)
                except OSError:
                    pass
                if self.mode == "ucast":                 # unicast map to every live subscriber
                    for l in self.langs:
                        for addr, seen in list(self.subs[l].values()):
                            if now - seen < 3 * SUB_EVERY:
                                self.rx.sendto(enc(m), addr)
                nxt_map = now + MAP_EVERY
            if now >= nxt_hb:
                for l in self.langs:
                    self._send(l, {"v": VERSION, "k": "hb", "ep": self.epoch, "l": l, "q": self.seq[l]})
                nxt_hb = now + HB_EVERY
            self.cpu["send"] += time.thread_time() - c0

    def _repair_loop(self):
        while not self.stop_ev.is_set():
            try:
                r, _, _ = select.select([self.rx], [], [], 0.25)
            except (OSError, ValueError):
                break
            if not r:
                continue
            try:
                b, addr = self.rx.recvfrom(65536)
            except OSError:
                break
            c0 = time.thread_time()
            try:
                m = dec(b)
            except ValueError:
                continue
            lang = m.get("l")
            if m.get("k") == "sub" and lang in self.subs:
                self.subs[lang][m.get("n")] = (addr, time.time())
            elif m.get("k") == "nack" and lang in self.hist:
                self.stats["nacks"] += 1
                if m.get("ep") not in (None, self.epoch):
                    continue
                for q in m.get("q", [])[:64]:
                    h = self.hist[lang].get(q)
                    if h is None:
                        self.stats["nack_miss"] += 1
                        continue
                    for d in h[1]:
                        self.rx.sendto(enc(dict(d, k="rep", t=time.time())), addr)
                        self.stats["repairs"] += 1
            self.cpu["repair"] += time.thread_time() - c0

    def snapshot(self):
        with self.cv:
            backlog = len(self.q)
        return {"backlog": backlog, "max_backlog": self.max_backlog, "stats": dict(self.stats),
                "cpu_s": dict(self.cpu), "subs": {l: len(v) for l, v in self.subs.items()}}


# ------------------------------------------------------------------------------------------------
class NodeNet:
    """The node side: joins the control group, learns the map, joins its language's group (or
    subscribes by unicast), reorders, deduplicates, repairs, and calls on_segment(msg) in seq order."""

    def __init__(self, lang, node_id, on_segment, mode=None, hub=None, nack=True, nack_delay=0.12,
                 nack_retry=0.25, give_up=2.0, log=None, static_group=False):
        self.lang, self.node, self.on_segment = lang, node_id, on_segment
        self.mode, self.hub = mode, hub          # hub = (ip, port) if known; else taken from the map
        self.bcast = None                        # learned from control beacon ("text" | "audio")
        self.nack_on, self.nack_delay, self.nack_retry, self.give_up = nack, nack_delay, nack_retry, give_up
        self.log = log or (lambda **k: None)
        self.ep = None
        self.next_q = 1                          # next seq to deliver
        self.have = {}                           # seq -> {frag i: text}, plus meta
        self.meta = {}
        self.missing = {}                        # seq -> (first_seen_missing, last_nack, n_nacks)
        self.latest = 0
        self.stats = collections.Counter()
        self.delay = []                          # first-copy delivery delay (t_recv - t_send) per seq
        self.repair_lat = []
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.ctrl = mcast_rx_socket(*CONTROL)
        self.data = None
        if static_group and (self.mode in (None, "mcast")) and lang in CANONICAL_GROUPS:
            g = CANONICAL_GROUPS[lang]
            self.data = mcast_rx_socket(g[0], g[1])
            self.log(ev="net_join", group=list(g), mode="mcast", hub=self.hub, static=True)
        self.uc = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)   # nack/sub/rep
        self.uc.bind(("", 0))
        self.uc.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        self.cpu = 0.0
        self.th = threading.Thread(target=self._loop, daemon=True, name="node-net")

    def start(self):
        self.th.start()
        return self

    def close(self):
        """Stop and release the sockets (leaves the multicast groups), e.g. on a language switch."""
        self.stop_ev.set()
        if self.th.is_alive() and self.th is not threading.current_thread():
            self.th.join(1.0)
        for sk in (self.ctrl, self.data, self.uc):
            if sk is not None:
                try:
                    sk.close()
                except OSError:
                    pass

    def _join(self, m):
        g = m["langs"].get(self.lang)
        if m.get("bcast"):
            self.bcast = m["bcast"]
        if self.mode is None:
            self.mode = m.get("mode", "mcast")
        if self.hub is None:
            self.hub = tuple(m["repair"])
        if self.mode == "mcast" and g and self.data is None:
            self.data = mcast_rx_socket(g[0], g[1])
            self.log(ev="net_join", group=g, mode=self.mode, bcast=self.bcast, hub=self.hub)

    def _send_hub(self, d):
        if self.hub:
            try:
                self.uc.sendto(enc(d), tuple(self.hub))
            except OSError:
                self.stats["uc_err"] += 1

    def _new_epoch(self, ep):
        if self.ep is not None:
            self.log(ev="net_epoch", old=self.ep, new=ep)
        self.ep, self.next_q, self.latest = ep, None, 0
        self.have.clear(); self.meta.clear(); self.missing.clear()

    def _on_msg(self, m, t_recv):
        k = m.get("k")
        if k == "map":
            self._join(m)
            return
        if m.get("l") != self.lang:
            return
        ep = m.get("ep")
        if ep != self.ep:
            self._new_epoch(ep)
        q = m.get("q", 0)
        if self.next_q is None:              # first contact (or new epoch): start from here
            self.next_q = q if k in ("seg", "rep") else q + 1
            self.stats["start_seq"] = self.next_q
        if k == "hb":
            self.stats["hb"] += 1
            self.latest = max(self.latest, q)
            for s in range(self.next_q, q + 1):
                if s not in self.have and s not in self.missing:
                    self.missing[s] = (t_recv, 0.0, 0)
                    self.stats["gaps"] += 1
            return
        if k not in ("seg", "rep"):
            return
        self.latest = max(self.latest, q)
        if q < self.next_q:
            self.stats["dup_old"] += 1
            return
        fi, fn = m.get("f", [0, 1])
        frs = self.have.setdefault(q, {})
        if fi in frs:
            self.stats["dup"] += 1
            return
        frs[fi] = m.get("x", "")
        if q not in self.meta:
            self.meta[q] = {"s": m.get("s"), "e": m.get("e"), "t_send": m.get("t"), "t_recv": t_recv,
                            "n": fn, "via": k, "r": m.get("r")}
            if k == "seg":
                self.delay.append(t_recv - m.get("t", t_recv))
        if k == "rep":
            self.stats["rep_rx"] += 1
        for s in range(self.next_q, q):
            if s not in self.have and s not in self.missing:
                self.missing[s] = (t_recv, 0.0, 0)
                self.stats["gaps"] += 1
        if len(frs) == fn:
            if q in self.missing:
                t_miss = self.missing.pop(q)[0]
                self.repair_lat.append(t_recv - t_miss)
                self.stats["repaired" if k == "rep" else "late_fill"] += 1
        self._deliver()

    def _deliver(self):
        while self.next_q is not None:
            q = self.next_q
            frs, meta = self.have.get(q), self.meta.get(q)
            if frs is not None and meta and len(frs) == meta["n"]:
                text = "".join(frs[i] for i in range(meta["n"]))
                self.have.pop(q); self.meta.pop(q)
                self.missing.pop(q, None)
                self.stats["delivered"] += 1
                self.next_q = q + 1
                self.on_segment(dict(meta, q=q, x=text, l=self.lang, t_deliver=time.time()))
                continue
            break

    def _housekeep(self, now):
        if self.next_q is None:
            return
        for s in list(self.missing):
            t0, t_last, n = self.missing[s]
            if s < self.next_q:
                self.missing.pop(s)
                continue
            if now - t0 > self.give_up:
                self.missing.pop(s)
                self.have.pop(s, None); self.meta.pop(s, None)
                self.stats["lost"] += 1
                self.log(ev="net_lost", seq=s, waited_s=round(now - t0, 3), nacks=n)
                if s == self.next_q:
                    self.next_q = s + 1
                    self._deliver()
                continue
            if self.nack_on and now - t0 >= self.nack_delay and now - t_last >= self.nack_retry:
                self._send_hub({"v": VERSION, "k": "nack", "ep": self.ep, "l": self.lang, "q": [s], "n": self.node})
                self.missing[s] = (t0, now, n + 1)
                self.stats["nacks"] += 1
        # a seq that is next but neither held nor known missing (e.g. all copies of the newest seg lost
        # and no later traffic yet) is caught by the heartbeat path above.

    def _loop(self):
        nxt_sub = 0.0
        while not self.stop_ev.is_set():
            socks = [self.ctrl, self.uc] + ([self.data] if self.data is not None else [])
            r, _, _ = select.select(socks, [], [], 0.05)
            now = time.time()
            c0 = time.thread_time()
            for s in r:
                try:
                    b, _ = s.recvfrom(65536)
                    m = dec(b)
                except (OSError, ValueError):
                    continue
                self.stats["rx_dgrams"] += 1
                with self.lock:
                    self._on_msg(m, time.time())
            with self.lock:
                self._housekeep(now)
            if self.hub and now >= nxt_sub:          # keep-alive (and the subscription in ucast mode)
                self._send_hub({"v": VERSION, "k": "sub", "l": self.lang, "n": self.node, "t": now})
                nxt_sub = now + SUB_EVERY
            self.cpu += time.thread_time() - c0

    def snapshot(self):
        with self.lock:
            return {"stats": dict(self.stats), "next_q": self.next_q, "latest": self.latest,
                    "missing": len(self.missing), "cpu_s": round(self.cpu, 3), "mode": self.mode}
