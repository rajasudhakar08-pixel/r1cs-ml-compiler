"""Fixed-point quantization of a small ONNX MLP (MatMul/Add/Relu)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


@dataclass
class FixedPointWeights:
    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray
    frac_bits: int
    value_bits: int
    digest: str

    @property
    def input_dim(self) -> int:
        return self.W1.shape[0]

    @property
    def hidden_dim(self) -> int:
        return self.W1.shape[1]

    @property
    def output_dim(self) -> int:
        return self.W2.shape[1]

    def to_dict(self) -> dict:
        return {
            "frac_bits": self.frac_bits,
            "value_bits": self.value_bits,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "digest": self.digest,
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2.tolist(),
        }


def quantize_fixed(values: np.ndarray, frac_bits: int) -> np.ndarray:
    """quantize x -> round(x * 2^frac_bits) as int64."""
    return np.rint(values.astype(np.float64) * (1 << frac_bits)).astype(np.int64)


def load_onnx_weights(path: str | Path) -> dict[str, np.ndarray]:
    """Load W1, b1, W2, b2 from a simple two-layer ONNX MLP."""
    model = onnx.load(str(path))
    ops = {node.op_type for node in model.graph.node}
    unsupported = ops - {"MatMul", "Add", "Relu"}
    if unsupported:
        raise ValueError(f"unsupported ONNX ops: {sorted(unsupported)}")
    initializers = {
        init.name: numpy_helper.to_array(init).astype(np.float64)
        for init in model.graph.initializer
    }
    missing = {"W1", "b1", "W2", "b2"} - set(initializers)
    if missing:
        raise ValueError(f"missing expected initializers: {sorted(missing)}")
    return initializers


def quantize_weights(
    floats: dict[str, np.ndarray], frac_bits: int, value_bits: int
) -> FixedPointWeights:
    """Quantize weights and biases for fixed-point inference.

    Activations use scale 2^frac_bits; products of two activations/weights use
    scale 2^(2*frac_bits), so biases are quantized at the doubled scale.
    """
    W1 = quantize_fixed(floats["W1"], frac_bits)
    W2 = quantize_fixed(floats["W2"], frac_bits)
    b1 = quantize_fixed(floats["b1"], 2 * frac_bits)
    b2 = quantize_fixed(floats["b2"], 2 * frac_bits)
    payload = {
        "frac_bits": frac_bits,
        "value_bits": value_bits,
        "W1": W1.tolist(),
        "b1": b1.tolist(),
        "W2": W2.tolist(),
        "b2": b2.tolist(),
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return FixedPointWeights(W1, b1, W2, b2, frac_bits, value_bits, digest)


def float_forward(floats: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ floats["W1"] + floats["b1"], 0.0)
    return h @ floats["W2"] + floats["b2"]


def fixed_forward(fp: FixedPointWeights, x: np.ndarray) -> np.ndarray:
    """Reference integer forward pass (no constraints), returns fixed-point ints."""
    xq = quantize_fixed(x, fp.frac_bits)
    acc1 = xq @ fp.W1 + fp.b1
    hq = np.maximum(acc1, 0) >> fp.frac_bits
    acc2 = hq @ fp.W2 + fp.b2
    return acc2 >> fp.frac_bits
