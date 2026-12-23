"""Listener wire protocol, version 1 (web app -> browser listener pages and bench/listen_client.py).
In the demo the pages are served by the hub (captions only) and by each node (its language, with
audio); in the earlier single-box design (HISTORY.md) they were the phones' receivers.

Transport: one WebSocket per listener at  ws://<hub or node>/ws/listen?lang=XX&audio=0|1&codec=LIST&src=0|1
  lang   channel: 'en' or an NLLB code (fra_Latn, dzo_Tibt, ...); ISO 639-1/3 aliases accepted
  audio  1 = also send this channel's speech audio (default 0: captions only)
  codec  client preference list, e.g. "opus,ulaw,pcm"; the server picks the first it can encode
  src    1 = also send the English source text events (lang 'en') for bilingual captions
  code   listener code, only if the server was started with one
The server never compresses frames (permessage-deflate off): each message is built once and the
same bytes are written to every subscriber of the channel.

Server -> client TEXT messages (UTF-8 JSON objects, field "type"):
  hello    {"type","v":1,"client_id","lang","audio","codec","codecs":[..],"src","frame_ms",
            "t_server","live","channels":[..],"seq":{"text","fseq","aseq"}}
           seq = the channel's last assigned counters when this client subscribed; the first
           final the client can receive has fseq = seq.fseq + 1.
  history  {"type","lang","items":[final text events],"partial":event|null,"en":{...}|absent}
           context for a newly joined listener; NOT part of the live sequence.
  text     {"type":"text","lang","seg","rev","final","text","seq","t_src_end","t_emit",
            ["fseq" (finals only)], ["stable" (partials: chars unlikely to change)], extra...}
           seg  = segment id chosen by the pipeline (shared by the English and all
                  translations of the same utterance, so captions can be paired);
           rev  = per-(channel,seg) revision, increasing; a partial replaces the previous
                  partial of the same seg; a final closes the seg.
           seq  = per-channel counter of all text events (partials may be coalesced for slow
                  clients, so gaps in seq are allowed); fseq = per-channel counter of finals,
                  which are never coalesced or dropped: a gap in fseq is a bug.
           t_src_end = epoch seconds at which the source speech covered by this event ended;
           t_emit    = epoch seconds at which the pipeline (or node) published it.
  audio    {"type":"audio","on","codec"}                      ack of an audio/codec change
  drop     {"type":"drop","lang","ranges":[[first,last],..],"frames","audio_s"}
           this client was too slow: the listed audio frame seqs were discarded for it only.
  notice   {"type":"notice","code","text","lang","seq":{"text","fseq","aseq"}}
           e.g. code "session_end"; seq = channel counters at that moment (completeness check).
  live     {"type":"live","on":bool}                           speaker active / idle
  pong     {"type":"pong","t":<client value echoed>,"ts":<server epoch s>}
  error    {"type":"error","code","message"}   followed by a close

Server -> client BINARY messages: one audio frame = 40-byte little-endian header + payload
  off size field
  0   u8   magic 0x53 ('S')
  1   u8   version 1
  2   u8   codec: 0 = PCM s16le, 1 = G.711 mu-law (8 bit), 2 = Opus
  3   u8   flags: bit0 FIRST frame of a segment, bit1 LAST frame of a segment
  4   u8   channel index (server.channels.CHANNELS order; 0 = en)
  5   u8   header length in bytes (40); clients must skip to this offset
  6   u16  number of Opus packets in the payload (0 for PCM / mu-law)
  8   u32  segment id
  12  u32  seq: per-channel audio frame counter, identical across codecs (frame k of a publish
           call has the same seq for PCM, mu-law and Opus subscribers)
  16  u32  sample rate of the decoded audio (Hz)
  20  u32  number of decoded samples in this frame (mono)
  24  f64  t_src_end (epoch s)
  32  f64  t_emit (epoch s, when the pipeline published the chunk)
  40  ...  payload: PCM = n_samples int16; mu-law = n_samples bytes;
           Opus = n_packets x (u16 length + packet), 20 ms per packet, one continuous Opus
           stream per channel (decoder state may be kept across frames and segments)
A frame carries at most frame_ms (hello) of audio; a TTS chunk is split into such frames and all
of them are sent immediately (no pacing): the client schedules playback with a jitter buffer.
A zero-sample frame with the LAST flag only marks the end of a segment.

Client -> server TEXT messages:
  {"type":"ping","t":<any number>}                          -> pong (clock offset estimation)
  {"type":"set", "lang"?:id, "audio"?:bool, "codec"?:"opus,ulaw,pcm", "src"?:bool}
           lang change -> new hello + history; audio/codec change -> "audio" ack
"""
import json
import struct

VERSION = 1
MAGIC = 0x53
HEADER = struct.Struct("<BBBBBBHIIIIdd")
HEADER_LEN = HEADER.size
assert HEADER_LEN == 40

CODEC_PCM, CODEC_ULAW, CODEC_OPUS = 0, 1, 2
CODEC_IDS = {"pcm": CODEC_PCM, "ulaw": CODEC_ULAW, "opus": CODEC_OPUS}
CODEC_NAMES = {v: k for k, v in CODEC_IDS.items()}

FLAG_FIRST, FLAG_LAST = 0x01, 0x02

OP_TEXT, OP_BINARY = 0x1, 0x2
_LEN1 = struct.Struct("!BB")
_LEN2 = struct.Struct("!BBH")
_LEN3 = struct.Struct("!BBQ")


def ws_header(opcode, n):
    """RFC 6455 server-to-client frame header (FIN set, no mask, no extensions)."""
    b0 = 0x80 | opcode
    if n < 126:
        return _LEN1.pack(b0, n)
    if n < 65536:
        return _LEN2.pack(b0, 126, n)
    return _LEN3.pack(b0, 127, n)


def ws_frame(opcode, payload):
    """A complete, unmasked WebSocket frame: written as-is to every subscriber's transport."""
    return ws_header(opcode, len(payload)) + payload


def pack_audio(codec, flags, ch_index, n_packets, seg, seq, sample_rate, n_samples,
               t_src_end, t_emit):
    return HEADER.pack(MAGIC, VERSION, codec, flags, ch_index, HEADER_LEN, n_packets,
                       seg & 0xFFFFFFFF, seq & 0xFFFFFFFF, sample_rate, n_samples,
                       float(t_src_end or 0.0), float(t_emit or 0.0))


def unpack_audio(buf):
    """Parse a binary audio message -> (header dict, payload memoryview)."""
    if len(buf) < HEADER_LEN:
        raise ValueError(f"short audio frame ({len(buf)} bytes)")
    (magic, ver, codec, flags, ch, hlen, npk, seg, seq, sr, ns, t_src, t_emit) = HEADER.unpack_from(buf, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic 0x{magic:02x}")
    if ver != VERSION:
        raise ValueError(f"unsupported version {ver}")
    if hlen < HEADER_LEN or hlen > len(buf):
        raise ValueError(f"bad header length {hlen}")
    h = {"codec": codec, "flags": flags, "ch": ch, "hlen": hlen, "n_packets": npk, "seg": seg,
         "seq": seq, "sample_rate": sr, "n_samples": ns, "t_src_end": t_src, "t_emit": t_emit}
    return h, memoryview(buf)[hlen:]


def split_opus(payload, n_packets):
    """Opus payload -> list of packet bytes. Raises ValueError on a malformed payload."""
    out, off, mv = [], 0, memoryview(payload)
    for _ in range(n_packets):
        if off + 2 > len(mv):
            raise ValueError("truncated opus packet length")
        n = mv[off] | (mv[off + 1] << 8)
        off += 2
        if off + n > len(mv):
            raise ValueError("truncated opus packet")
        out.append(bytes(mv[off:off + n]))
        off += n
    if off != len(mv):
        raise ValueError(f"{len(mv) - off} trailing bytes after {n_packets} opus packets")
    return out


def dumps(obj):
    """Compact UTF-8 JSON (non-ASCII kept as UTF-8: Tibetan text stays 3 bytes/char, not 6)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
