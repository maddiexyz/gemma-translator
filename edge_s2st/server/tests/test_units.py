"""Unit tests: wire format, codecs, channel table.   python -m unittest server.tests.test_units -v"""
import math
import os
import sys
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from server import channels as C  # noqa: E402
from server import codecs as K  # noqa: E402
from server import protocol as P  # noqa: E402


class TestProtocol(unittest.TestCase):
    def test_header_roundtrip(self):
        b = P.pack_audio(P.CODEC_OPUS, P.FLAG_FIRST | P.FLAG_LAST, 7, 3, 2**32 + 5, 123456, 24000, 480,
                         1765900000.25, 1765900000.75) + b"xyz"
        h, payload = P.unpack_audio(b)
        self.assertEqual((h["codec"], h["flags"], h["ch"], h["n_packets"], h["seg"], h["seq"]),
                         (P.CODEC_OPUS, 3, 7, 3, 5, 123456))
        self.assertEqual((h["sample_rate"], h["n_samples"], h["hlen"]), (24000, 480, 40))
        self.assertAlmostEqual(h["t_src_end"], 1765900000.25)
        self.assertEqual(bytes(payload), b"xyz")

    def test_ws_header_lengths(self):
        for n, hl in ((0, 2), (125, 2), (126, 4), (65535, 4), (65536, 10)):
            h = P.ws_header(P.OP_BINARY, n)
            self.assertEqual(len(h), hl)
            self.assertEqual(h[0], 0x82)
        self.assertEqual(P.ws_header(P.OP_TEXT, 3), bytes([0x81, 3]))

    def test_split_opus(self):
        pk = [b"\x01\x02", b"", b"abc"]
        payload = b"".join(len(p).to_bytes(2, "little") + p for p in pk)
        self.assertEqual(P.split_opus(payload, 3), pk)
        with self.assertRaises(ValueError):
            P.split_opus(payload + b"\x00", 3)

    def test_json_keeps_utf8(self):
        s = "རྫོང་ཁ"
        self.assertEqual(P.dumps({"t": s}).decode("utf-8"), '{"t":"%s"}' % s)


class TestULaw(unittest.TestCase):
    def test_matches_audioop(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            try:
                import audioop
            except ImportError:
                self.skipTest("audioop not available (Python >= 3.13)")
        x = np.arange(-32768, 32768, dtype=np.int16)
        ours = K.ulaw_encode(x)
        ref = audioop.lin2ulaw(x.tobytes(), 2)
        self.assertEqual(ours, ref)
        dec = K.ulaw_decode(ref)
        ref_dec = np.frombuffer(audioop.ulaw2lin(ref, 2), dtype=np.int16)
        np.testing.assert_array_equal(dec, ref_dec)


def _tone(sr, secs, f=440.0):
    t = np.arange(int(sr * secs)) / sr
    return (0.4 * 32767 * np.sin(2 * math.pi * f * t)).astype(np.int16)


class TestEncoder(unittest.TestCase):
    def test_frames_aligned_across_codecs(self):
        enc = K.ChannelEncoder(frame_ms=200)
        codecs = [P.CODEC_PCM, P.CODEC_ULAW] + ([P.CODEC_OPUS] if K.load_opus() else [])
        for sr in (16000, 22050, 24000):
            for secs in (0.0, 0.01, 0.2, 1.0, 1.21, 2.5):
                x = _tone(sr, secs)
                n_frames, out = enc.encode(x, sr, codecs)
                self.assertEqual(n_frames, max(1, math.ceil(len(x) / (sr * 200 // 1000))))
                for codec, (rate, frames) in out.items():
                    self.assertEqual(len(frames), n_frames, (sr, secs, codec))
                pcm_total = sum(f[0] for f in out[P.CODEC_PCM][1])
                self.assertEqual(pcm_total, len(x))
                ulaw_rate, uf = out[P.CODEC_ULAW]
                self.assertEqual(ulaw_rate, 16000)
                self.assertLessEqual(abs(sum(f[0] for f in uf) - round(len(x) * 16000 / sr)), 1)
                for ns, payload, npk in uf:
                    self.assertEqual(len(payload), ns)
        enc.close()

    @unittest.skipUnless(K.load_opus(), "libopus not available")
    def test_opus_roundtrip(self):
        for sr in (16000, 22050):
            enc = K.ChannelEncoder(frame_ms=200)
            x = _tone(sr, 1.0, 300.0)
            n_frames, out = enc.encode(x, sr, [P.CODEC_OPUS])
            rate, frames = out[P.CODEC_OPUS]
            self.assertEqual(rate, K.opus_rate_for(sr))
            dec = K.OpusDecoder(rate)
            pcm = []
            for ns, payload, npk in frames:
                pk = P.split_opus(payload, npk)
                self.assertEqual(len(pk), npk)
                got = [dec.decode(p) for p in pk]
                self.assertEqual(sum(len(g) for g in got), ns)
                pcm.extend(got)
            y = np.concatenate(pcm).astype(np.float64)
            ref = K.resample_i16(x, sr, rate).astype(np.float64)
            self.assertGreaterEqual(len(y), len(ref))         # padded to whole packets + look-ahead
            rms_ref = np.sqrt(np.mean(ref ** 2))
            rms_mid = np.sqrt(np.mean(y[len(y) // 4: 3 * len(y) // 4] ** 2))
            self.assertGreater(rms_mid, 0.7 * rms_ref)        # the tone survives coding
            enc.close()


class TestChannels(unittest.TestCase):
    def test_targets_match_mt_engine(self):
        path = os.path.join(os.path.dirname(__file__), "..", "..", "s2st", "mt_nllb_ort2.py")
        with open(path, encoding="utf-8") as f:
            src = f.read()
        ns = {}
        start = src.index("TARGETS = [")
        exec(src[start: src.index("]", start) + 1], ns)       # read the list without importing ORT
        self.assertEqual(C.TARGETS, ns["TARGETS"])

    def test_aliases(self):
        self.assertEqual(C.resolve("fr"), "fra_Latn")
        self.assertEqual(C.resolve("DZO_TIBT"), "dzo_Tibt")
        self.assertEqual(C.resolve("eng"), "en")
        self.assertIsNone(C.resolve("xx"))
        self.assertEqual(len(C.CHANNELS), 11)


if __name__ == "__main__":
    unittest.main()
