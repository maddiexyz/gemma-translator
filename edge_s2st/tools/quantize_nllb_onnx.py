"""Quantize the exported NLLB graphs for the ONNX Runtime engine.

  int8 : dynamic quantization of weight MatMuls (MatMulInteger; on ARM64 MLAS runs it with
         SDOT/UDOT dot-product kernels). Attention MatMuls (both inputs dynamic) stay fp32.
  int4 : weight-only 4-bit blockwise MatMulNBits (block 32, symmetric); accuracy_level 4 =
         int8 activations x int4 weights, which MLAS runs with dot-product kernels on ARM64
         and VNNI on x86. Halves weight bytes again versus int8 -> fewer bytes per decode step.

Writes <name>.int8.onnx / <name>.int4.onnx next to the fp32 graphs.
usage: python quantize_nllb_onnx.py MODEL_DIR int8|int4 [--graphs encoder,cross_kv,dec_step,head]
"""
import argparse
import os

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic


def q_int8(src, dst):
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul"],
                     extra_options={"MatMulConstBOnly": True,
                                    # contrib ops (MultiHeadAttention) defeat shape inference
                                    "DefaultTensorType": onnx.TensorProto.FLOAT},
                     use_external_data_format=True)


def q_int4(src, dst, block=32):
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    m = onnx.load(src)
    q = MatMulNBitsQuantizer(m, block_size=block, is_symmetric=True, accuracy_level=4)
    q.process()
    q.model.save_model_to_file(dst, use_external_data_format=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("mode", choices=["int8", "int4"])
    ap.add_argument("--graphs", default="encoder,cross_kv,dec_step,head")
    ap.add_argument("--block", type=int, default=32)
    a = ap.parse_args()
    for g in a.graphs.split(","):
        src = os.path.join(a.model_dir, f"{g}.onnx")
        dst = os.path.join(a.model_dir, f"{g}.{a.mode}.onnx")
        if a.mode == "int8":
            q_int8(src, dst)
        else:
            q_int4(src, dst, a.block)
        print("wrote", dst, flush=True)


if __name__ == "__main__":
    main()
