"""Compile a quantized two-layer MLP into an R1CS constraint system."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .gates import (
    WitnessBuilder,
    affine_layer,
    range_check_signed,
    relu,
    shift_right_fixed,
)
from .quant import FixedPointWeights, quantize_fixed, quantize_weights
from .r1cs import ConstraintSystem


@dataclass
class CompiledCircuit:
    cs: ConstraintSystem
    fp: FixedPointWeights
    output_vars: list[int]
    reference_witness: list[int]
    output_values: list[int]
    acc_bits: int = 0
    stats: dict = field(default_factory=dict)

    def witness_for(self, x: np.ndarray) -> tuple[list[int], list[int]]:
        """Generate a full R1CS witness and fixed-point outputs for input x."""
        _, witness, out_vars, out_values, _ = build(self.fp, x)
        if out_vars != self.output_vars:
            raise RuntimeError("circuit layout changed between compile and witness")
        return witness, out_values

    def verify(self, x: np.ndarray) -> bool:
        witness, _ = self.witness_for(x)
        ok, failing = self.cs.check(witness)
        return ok and failing is None

    def dequantize(self, fixed_outputs: list[int]) -> np.ndarray:
        # Final rescale brings 2^(2f)-scaled accumulator back to 2^f fixed point.
        scale = 2**self.fp.frac_bits
        return np.array(fixed_outputs, dtype=np.float64) / scale


def _acc_bits(value_bits: int, fan_in: int, num_layers: int = 2) -> int:
    # Product of two value_bits-wide numbers plus fan_in terms and bias.
    return 2 * value_bits + int(math.ceil(math.log2(max(fan_in, 2)))) + num_layers


def build(
    fp: FixedPointWeights, x: np.ndarray
) -> tuple[ConstraintSystem, list[int], list[int], list[int], int]:
    """Build both the circuit and its witness for one input in a single pass."""
    cs = ConstraintSystem()
    wb = WitnessBuilder(cs)
    xq = quantize_fixed(np.asarray(x, dtype=np.float64), fp.frac_bits)
    if xq.shape != (fp.input_dim,):
        raise ValueError(f"expected input shape ({fp.input_dim},), got {xq.shape}")

    x_vars: list[int] = []
    for val in xq:
        v = wb.var(int(val), label="input")
        range_check_signed(wb, v, int(val), fp.value_bits)
        x_vars.append(v)

    acc_bits = _acc_bits(fp.value_bits, max(fp.input_dim, fp.hidden_dim))
    layer1 = affine_layer(wb, x_vars, xq, fp.W1, fp.b1, acc_bits, tag="affine1")

    h_vars: list[int] = []
    h_values: list[int] = []
    for acc_var, acc_value, pos_bit in layer1:
        relu_var = relu(wb, acc_var, acc_value, pos_bit, acc_bits)
        qh_var = shift_right_fixed(
            wb, relu_var, max(acc_value, 0), fp.frac_bits, fp.value_bits, tag="rescale1"
        )
        h_vars.append(qh_var)
        h_values.append(max(acc_value, 0) >> fp.frac_bits)

    layer2 = affine_layer(
        wb, h_vars, np.array(h_values, dtype=np.int64), fp.W2, fp.b2, acc_bits, tag="affine2"
    )
    out_vars = [
        shift_right_fixed(wb, acc_var, acc_value, fp.frac_bits, fp.value_bits, tag="rescale2")
        for acc_var, acc_value, _ in layer2
    ]
    out_values = [acc_value >> fp.frac_bits for _, acc_value, _ in layer2]
    return cs, wb.values, out_vars, out_values, acc_bits


def compile_circuit(fp: FixedPointWeights, sample_input: np.ndarray) -> CompiledCircuit:
    cs, witness, out_vars, out_values, acc_bits = build(fp, sample_input)
    stats = cs.constraint_counts()
    stats.update(
        {
            "variables": cs.num_variables,
            "frac_bits": fp.frac_bits,
            "value_bits": fp.value_bits,
            "accumulator_bits": acc_bits,
            "model_digest": fp.digest[:16],
        }
    )
    return CompiledCircuit(cs, fp, out_vars, witness, out_values, acc_bits, stats)


def choose_value_bits(
    floats: dict[str, np.ndarray],
    calibration_inputs: np.ndarray,
    frac_bits: int = 8,
    start_bits: int = 8,
    max_bits: int = 24,
) -> FixedPointWeights:
    """Increase value width until every witness value fits without overflow."""
    for bits in range(start_bits, max_bits + 1):
        fp = quantize_weights(floats, frac_bits, bits)
        try:
            build(fp, calibration_inputs[0])
        except OverflowError:
            continue
        # Check all calibration samples so later inputs are unlikely to overflow.
        if all(_fits(fp, row) for row in calibration_inputs):
            return fp
    raise OverflowError(
        f"no bit width <= {max_bits} fits this model/input range; reduce frac_bits"
    )


def _fits(fp: FixedPointWeights, x: np.ndarray) -> bool:
    try:
        build(fp, x)
    except OverflowError:
        return False
    return True
