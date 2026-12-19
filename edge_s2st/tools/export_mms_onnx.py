"""Export Meta MMS-TTS (transformers VitsModel) checkpoints to a two-graph ONNX voice and verify
it against PyTorch.

Graphs (same calling convention as the deterministic Piper voices made by tts/prepare_piper.py,
so s2st/tts.py runs both with one code path):
  enc.onnx  inputs  input [1,T] int64 (MMS character ids, blanks interspersed)
                    scales [3] float32 = [noise_scale, length_scale, noise_w]
                    noise_dp [1,2,Ndp] float32  standard-normal buffer, Ndp >= T (SDP noise)
                    noise_z  [1,192,Nz] float32 standard-normal buffer, Nz >= F (prior noise)
            outputs z [1,192,F] (latent after the reverse flow = HiFi-GAN input)
                    dur [1,T] float32 (frames per input token; sum = F; gives char/audio alignment)
  dec.onnx  input z [1,192,F] -> output audio [1,F*256] float32 in [-1, 1] (16 kHz)
The noise is an input (sliced inside the graph to the length it needs) so a run is a pure
function of (text, scales, noise buffers): with a seeded buffer every utterance is reproducible,
and the HiFi-GAN decoder can be run on overlapping chunks of z for streaming.
The posterior encoder (training only) is not exported. Weight norm is folded first.

int8 variants: onnxruntime.quantization.quantize_dynamic (QUInt8 weights, default op set:
Conv/MatMul/Gather..., MatMulConstBOnly) of each graph -> enc.int8.onnx, dec.int8.onnx.

Verification on 3 FLORES-200 dev sentences per language:
  - token ids from s2st.tts.MMSFrontend == transformers VitsTokenizer
  - noise off (noise_scale = noise_w = 0): same number of frames and waveform correlation vs
    VitsModel.forward
  - seeded noise: torch.randn / torch.randn_like inside transformers' VITS module are replaced by
    slices of the same buffers that ORT gets, then the same comparison
  - int8 / int8-decoder-only vs fp32 ORT
The tokenizer check is also run over all 997 FLORES dev references.

usage: python tools/export_mms_onnx.py [dzo mya zlm]
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from s2st.tts import MMSFrontend, noise_buffers  # noqa: E402

TTS_ROOT = os.environ.get("TTS_MODEL_DIR", "/data/models/tts")
FLORES = "/data/eval/flores200/dev"
OPSET = 17
NOISE_SEED = 1234


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fold_weight_norm(model):
    from torch.nn.utils import parametrize
    n = 0
    for mod in model.modules():
        if parametrize.is_parametrized(mod, "weight"):
            parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
            n += 1
    return n


def sdp_reverse(dp, inputs, padding_mask, latents):
    """VitsStochasticDurationPredictor.forward(reverse=True) with the noise passed in."""
    inputs = dp.conv_pre(inputs)
    inputs = dp.conv_dds(inputs, padding_mask)
    inputs = dp.conv_proj(inputs) * padding_mask
    flows = list(reversed(dp.flows))
    flows = flows[:-2] + [flows[-1]]  # remove a useless vflow (as in transformers)
    for flow in flows:
        latents = torch.flip(latents, [1])
        latents, _ = flow(latents, padding_mask, global_conditioning=inputs, reverse=True)
    log_duration, _ = torch.split(latents, [1, 1], dim=1)
    return log_duration


class Enc(nn.Module):
    """text encoder + stochastic duration predictor + length regulation + prior sampling + flow.
    Mirrors transformers' VitsModel.forward (batch 1, single speaker) line by line."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input, scales, noise_dp, noise_z):
        m = self.m
        noise_scale, length_scale, noise_w = scales[0], scales[1], scales[2]
        input_padding_mask = torch.ones_like(input).unsqueeze(-1).to(torch.float32)  # [1,T,1]
        out = m.text_encoder(input_ids=input, padding_mask=input_padding_mask, attention_mask=None,
                             return_dict=True)
        hidden_states = out.last_hidden_state.transpose(1, 2)
        input_padding_mask = input_padding_mask.transpose(1, 2)  # [1,1,T]
        prior_means, prior_log_variances = out.prior_means, out.prior_log_variances  # [1,T,192]
        T = input.shape[1]
        dp_noise = noise_dp[:, :, :T] * noise_w
        log_duration = sdp_reverse(m.duration_predictor, hidden_states, input_padding_mask, dp_noise)
        duration = torch.ceil(torch.exp(log_duration) * input_padding_mask * length_scale)  # [1,1,T]
        predicted_lengths = torch.clamp_min(torch.sum(duration, [1, 2]), 1).long()
        indices = torch.arange(predicted_lengths.max(), dtype=predicted_lengths.dtype)
        output_padding_mask = indices.unsqueeze(0) < predicted_lengths.unsqueeze(1)
        output_padding_mask = output_padding_mask.unsqueeze(1).to(input_padding_mask.dtype)
        attn_mask = torch.unsqueeze(input_padding_mask, 2) * torch.unsqueeze(output_padding_mask, -1)
        batch_size, _, output_length, input_length = attn_mask.shape
        cum_duration = torch.cumsum(duration, -1).view(batch_size * input_length, 1)
        indices = torch.arange(output_length, dtype=duration.dtype)
        valid_indices = indices.unsqueeze(0) < cum_duration
        valid_indices = valid_indices.to(attn_mask.dtype).view(batch_size, input_length, output_length)
        padded_indices = valid_indices - nn.functional.pad(valid_indices, [0, 0, 1, 0, 0, 0])[:, :-1]
        attn = padded_indices.unsqueeze(1).transpose(2, 3) * attn_mask
        prior_means = torch.matmul(attn.squeeze(1), prior_means).transpose(1, 2)  # [1,192,F]
        prior_log_variances = torch.matmul(attn.squeeze(1), prior_log_variances).transpose(1, 2)
        F = prior_means.shape[2]
        prior_latents = prior_means + noise_z[:, :, :F] * torch.exp(prior_log_variances) * noise_scale
        latents = m.flow(prior_latents, output_padding_mask, None, reverse=True)
        return latents * output_padding_mask, duration.squeeze(1)


class Dec(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, z):
        return self.m.decoder(z, None).squeeze(1)


def export(model, out_dir):
    enc, dec = Enc(model).eval(), Dec(model).eval()
    T = 41
    ids = torch.randint(1, model.config.vocab_size, (1, T), dtype=torch.long)
    ids[0, ::2] = 0
    scales = torch.tensor([0.667, 1.0, 0.8], dtype=torch.float32)
    ndp = torch.randn(1, 2, 256)
    nz = torch.randn(1, model.config.flow_size, 2048)
    with torch.no_grad():
        torch.onnx.export(enc, (ids, scales, ndp, nz), os.path.join(out_dir, "enc.onnx"),
                          input_names=["input", "scales", "noise_dp", "noise_z"],
                          output_names=["z", "dur"],
                          dynamic_axes={"input": {1: "T"}, "noise_dp": {2: "Ndp"},
                                        "noise_z": {2: "Nz"}, "z": {2: "F"}, "dur": {1: "T"}},
                          opset_version=OPSET, do_constant_folding=True, dynamo=False)
        z = torch.randn(1, model.config.flow_size, 37)
        torch.onnx.export(dec, (z,), os.path.join(out_dir, "dec.onnx"), input_names=["z"],
                          output_names=["audio"], dynamic_axes={"z": {2: "F"}, "audio": {1: "S"}},
                          opset_version=OPSET, do_constant_folding=True, dynamo=False)


def quantize(out_dir):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    params = {"weight_type": "QUInt8", "per_channel": False, "reduce_range": False,
              "op_types_to_quantize": "default (all of IntegerOpsRegistry)",
              "extra_options": {"MatMulConstBOnly": True}}
    for g in ("enc", "dec"):
        quantize_dynamic(os.path.join(out_dir, f"{g}.onnx"), os.path.join(out_dir, f"{g}.int8.onnx"),
                         weight_type=QuantType.QUInt8, per_channel=False, reduce_range=False,
                         extra_options={"MatMulConstBOnly": True})
    return params


def corr(a, b):
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    if n == 0 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def logspec(x, n_fft=512, hop=128):
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop] * np.hanning(n_fft)
    return np.log(np.abs(np.fft.rfft(frames, axis=1)) + 1e-5)


def compare(ref, ref_frames, out, out_frames):
    d = {"frames_ref": int(ref_frames), "frames_onnx": int(out_frames),
         "same_frames": bool(ref_frames == out_frames)}
    if len(ref) == len(out):
        diff = ref.astype(np.float64) - out.astype(np.float64)
        d["wave_corr"] = corr(ref, out)
        d["max_abs_diff"] = float(np.abs(diff).max())
        d["snr_db"] = float(10 * np.log10((ref.astype(np.float64) ** 2).sum() / max((diff ** 2).sum(), 1e-30)))
    ls_r, ls_o = logspec(ref), logspec(out)
    n = min(len(ls_r), len(ls_o))
    d["logspec_corr_overlap"] = corr(ls_r[:n].ravel(), ls_o[:n].ravel())
    return d


class TorchNoise:
    """Replace torch.randn / torch.randn_like inside transformers' VITS module with slices of the
    ORT noise buffers (the SDP calls torch.randn(B,2,T); the prior uses torch.randn_like(m))."""

    def __init__(self, mod, ndp, nz):
        self.mod, self.ndp, self.nz = mod, torch.from_numpy(ndp), torch.from_numpy(nz)

    def __enter__(self):
        mod = self.mod
        self.orig = mod.torch

        class Shim:
            def __getattr__(s, k):
                return getattr(torch, k)

        shim = Shim()
        ndp, nz = self.ndp, self.nz
        shim.randn = lambda *size, **kw: ndp[:, :, :size[2]].clone()
        shim.randn_like = lambda t, **kw: nz[:, :t.shape[1], :t.shape[2]].clone()
        mod.torch = shim
        return self

    def __exit__(self, *a):
        self.mod.torch = self.orig


def pick_sentences(lang, k=3):
    lines = [l.rstrip("\n") for l in open(os.path.join(FLORES, f"{lang}.dev"), encoding="utf-8")]
    order = sorted(range(len(lines)), key=lambda i: (len(lines[i]), i))
    idx = [order[int(len(order) * q)] for q in (0.10, 0.25, 0.40)][:k]
    return idx, lines


def verify(iso, lang, src, out_dir, report):
    import onnxruntime as ort
    import transformers.models.vits.modeling_vits as mv
    from transformers import VitsModel, VitsTokenizer
    tok = VitsTokenizer.from_pretrained(src)
    model = VitsModel.from_pretrained(src).eval()
    fe = MMSFrontend(out_dir)
    idx, lines = pick_sentences(lang)
    # tokenizer equivalence over every FLORES dev reference
    mism = []
    for i, line in enumerate(lines):
        a = tok(line)["input_ids"]
        b = fe.ids(line)
        if a != b:
            mism.append(i)
    report["tokenizer_check"] = {"sentences": len(lines), "mismatches": len(mism), "first_mismatches": mism[:10]}
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = {}
    for v in ("fp32", "int8"):
        sfx = "" if v == "fp32" else ".int8"
        sess[v] = (ort.InferenceSession(os.path.join(out_dir, f"enc{sfx}.onnx"), so, providers=["CPUExecutionProvider"]),
                   ort.InferenceSession(os.path.join(out_dir, f"dec{sfx}.onnx"), so, providers=["CPUExecutionProvider"]))
    ndp, nz = noise_buffers(NOISE_SEED, 2, 4096), noise_buffers(NOISE_SEED + 1, model.config.flow_size, 8192)

    def run_ort(enc_v, dec_v, ids, scales):
        z, dur = sess[enc_v][0].run(None, {"input": np.asarray(ids, np.int64)[None], "scales": scales,
                                           "noise_dp": ndp, "noise_z": nz})
        audio = sess[dec_v][1].run(None, {"z": z})[0][0]
        return audio, z.shape[2], dur[0]

    cases = []
    for i in idx:
        text = lines[i]
        ids = fe.ids(text)
        ent = {"flores_dev_idx": i, "chars": len(text), "tokens": len(ids),
               "token_ids_equal_hf": ids == tok(text)["input_ids"]}
        t_ids = torch.tensor([ids])
        for mode, (ns, nw) in (("noise_off", (0.0, 0.0)), ("seeded_noise", (0.667, 0.8))):
            model.noise_scale, model.noise_scale_duration, model.speaking_rate = ns, nw, 1.0
            scales = np.array([ns, 1.0, nw], np.float32)
            with torch.no_grad():
                if mode == "seeded_noise":
                    with TorchNoise(mv, ndp, nz):
                        o = model(t_ids)
                else:
                    o = model(t_ids)
            ref = o.waveform[0].numpy()
            ref_frames = int(o.sequence_lengths[0]) // 256
            res = {}
            a32, f32, d32 = run_ort("fp32", "fp32", ids, scales)
            res["onnx_fp32_vs_torch"] = compare(ref, ref_frames, a32, f32)
            a8, f8, d8 = run_ort("int8", "int8", ids, scales)
            res["onnx_int8_vs_onnx_fp32"] = compare(a32, f32, a8, f8)
            res["onnx_int8_vs_onnx_fp32"]["token_durations_equal_frac"] = float(np.mean(d32 == d8))
            a8d, f8d, _ = run_ort("fp32", "int8", ids, scales)
            res["onnx_int8dec_vs_onnx_fp32"] = compare(a32, f32, a8d, f8d)
            res["audio_seconds"] = round(len(a32) / 16000, 3)
            ent[mode] = res
        # determinism: two ORT runs with the same buffers give the same audio
        a1, _, _ = run_ort("fp32", "fp32", ids, np.array([0.667, 1.0, 0.8], np.float32))
        a2, _, _ = run_ort("fp32", "fp32", ids, np.array([0.667, 1.0, 0.8], np.float32))
        ent["deterministic_repeat"] = bool(np.array_equal(a1, a2))
        cases.append(ent)
        print(json.dumps({k: v for k, v in ent.items()}, ensure_ascii=False)[:600], flush=True)
    report["cases"] = cases


def main():
    from transformers import VitsModel
    want = sys.argv[1:] or ["dzo", "mya", "zlm"]
    fm = json.load(open(os.path.join(TTS_ROOT, "fetch_manifest.json"), encoding="utf-8"))
    agg_p = os.path.join(TTS_ROOT, "mms_export.json")
    agg = json.load(open(agg_p, encoding="utf-8")) if os.path.exists(agg_p) else {}
    torch.manual_seed(0)
    for iso in want:
        src_info = fm["mms_sources"][iso]
        lang, src = src_info["lang"], src_info["hf_snapshot"]
        out_dir = os.path.join(TTS_ROOT, lang, f"mms-{iso}")
        os.makedirs(out_dir, exist_ok=True)
        for f in ("vocab.json", "tokenizer_config.json", "config.json", "special_tokens_map.json"):
            data = open(os.path.join(src, f), "rb").read()
            open(os.path.join(out_dir, f), "wb").write(data)
        t0 = time.time()
        model = VitsModel.from_pretrained(src).eval()
        n_wn = fold_weight_norm(model)
        export(model, out_dir)
        qparams = quantize(out_dir)
        print(f"{iso}: exported + quantized in {time.time() - t0:.0f}s", flush=True)
        rep = {"lang": lang, "dir": os.path.relpath(out_dir, TTS_ROOT), "source_repo": src_info["repo"],
               "source_revision": src_info["revision"], "opset": OPSET, "weight_norm_folded": n_wn,
               "torch": torch.__version__, "exporter": "torch.onnx.export(dynamo=False)",
               "quantization": qparams, "noise_seed_for_verification": NOISE_SEED,
               "params": {k: int(sum(p.numel() for p in getattr(model, k).parameters()))
                          for k in ("text_encoder", "duration_predictor", "flow", "decoder")}}
        files = {}
        for f in sorted(os.listdir(out_dir)):
            p = os.path.join(out_dir, f)
            files[f] = {"size": os.path.getsize(p), "sha256": sha256(p)}
        rep["variants"] = {
            "fp32": {"files": {k: files[k] for k in ("enc.onnx", "dec.onnx")}},
            "int8": {"files": {k: files[k] for k in ("enc.int8.onnx", "dec.int8.onnx")}},
            "int8dec": {"files": {k: files[k] for k in ("enc.onnx", "dec.int8.onnx")}}}
        rep["frontend_files"] = {k: files[k] for k in ("vocab.json", "tokenizer_config.json", "config.json")}
        ver = {}
        verify(iso, lang, src, out_dir, ver)
        rep["verification"] = ver
        for v in rep["variants"]:
            rep["variants"][v]["verification"] = "see export.verification"
        json.dump(rep, open(os.path.join(out_dir, "export.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        agg[iso] = rep
        json.dump(agg, open(agg_p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"{iso}: done; tokenizer mismatches {ver['tokenizer_check']['mismatches']}", flush=True)


if __name__ == "__main__":
    main()
