"""Reusable R1CS gadgets: bit range checks, ReLU, fixed-point shifts, affine layers.

All gadgets operate through WitnessBuilder so that allocating a constraint
variable and producing its witness value happen together. That makes it much
harder to accidentally desynchronize the witness from the circuit.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .r1cs import ONE_VAR, P, ConstraintSystem, LinearComb, lc


@dataclass
class WitnessBuilder:
    cs: ConstraintSystem
    values: list[int] = field(default_factory=lambda: [1])

    def var(self, value: int, label: str = "") -> int:
        idx = self.cs.new_var(label)
        self.values.append(value % P)
        return idx

    def fixed(self, value: int, label: str = "") -> int:
        """Allocate a new variable constrained to equal a known constant."""
        idx = self.var(value, label)
        self.cs.assert_equal(lc((ONE_VAR, value)), lc((idx, 1)), tag="constant")
        return idx


def range_check_unsigned(wb: WitnessBuilder, var: int, value: int, bits: int) -> list[int]:
    """Prove 0 <= value < 2^bits by bit decomposition + booleanity."""
    if bits <= 0:
        raise ValueError("bits must be positive")
    if not 0 <= value < 2**bits:
        raise OverflowError(f"value {value} does not fit in {bits} unsigned bits")

    bit_vars: list[int] = []
    terms: list[tuple[int, int]] = []
    for i in range(bits):
        bit = (value >> i) & 1
        bv = wb.var(bit, label=f"bit[{i}]")
        wb.cs.add(lc((bv, 1)), lc((bv, 1)), lc((bv, 1)), tag="boolean")
        bit_vars.append(bv)
        terms.append((bv, 1 << i))
    wb.cs.assert_equal(lc(*terms), lc((var, 1)), tag="decomposition")
    return bit_vars


def range_check_signed(wb: WitnessBuilder, var: int, value: int, bits: int) -> int:
    """Prove -(2^(bits-1)-1) <= value <= 2^(bits-1)-1.

    Returns the sign indicator: 1 when value >= 0, 0 when value < 0.
    Shifting by 2^(bits-1) maps the range to [1, 2^bits - 1], so the top bit
    of the unsigned decomposition is exactly the non-negativity indicator.
    """
    limit = (1 << (bits - 1)) - 1
    if not -limit <= value <= limit:
        raise OverflowError(f"value {value} does not fit in {bits} signed bits")
    offset = 1 << (bits - 1)
    shifted_var = wb.var(value + offset, label="shifted")
    wb.cs.assert_equal(lc((var, 1), (ONE_VAR, offset)), lc((shifted_var, 1)), tag="offset")
    bits_vars = range_check_unsigned(wb, shifted_var, value + offset, bits)
    return bits_vars[-1]


def relu(
    wb: WitnessBuilder, v_var: int, v_value: int, pos_bit: int, bits: int
) -> int:
    """Constrain q = max(v, 0), given pos_bit from range_check_signed(v)."""
    q_value = max(v_value, 0)
    q_var = wb.var(q_value, label="relu")
    range_check_unsigned(wb, q_var, q_value, bits - 1)
    # pos = 1 => q - v = 0;  pos = 0 => q = 0
    wb.cs.add(lc((q_var, 1), (v_var, -1)), lc((pos_bit, 1)), {}, tag="relu")
    wb.cs.add(lc((q_var, 1)), lc((ONE_VAR, 1), (pos_bit, -1)), {}, tag="relu")
    return q_var


def shift_right_fixed(
    wb: WitnessBuilder,
    var: int,
    value: int,
    frac_bits: int,
    value_bits: int,
    tag: str = "rescale",
) -> int:
    """Constrain q = value >> frac_bits with remainder 0 <= rem < 2^frac_bits.

    Python's `>>` is an arithmetic (floor) shift, so `value = 2^f * q + rem`
    holds for both positive and negative values.
    """
    q_value = value >> frac_bits
    rem_value = value - (q_value << frac_bits)
    q_var = wb.var(q_value, label="fixed_out")
    rem_var = wb.var(rem_value, label="fixed_rem")
    range_check_signed(wb, q_var, q_value, value_bits)
    range_check_unsigned(wb, rem_var, rem_value, frac_bits)
    wb.cs.assert_equal(
        lc((q_var, 1 << frac_bits), (rem_var, 1)), lc((var, 1)), tag=tag
    )
    return q_var


def affine_layer(
    wb: WitnessBuilder,
    x_vars: list[int],
    x_values: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    acc_bits: int,
    tag: str = "affine",
) -> list[tuple[int, int, int]]:
    """Compute y = x @ weights + bias and constrain every output accumulator."""
    results: list[tuple[int, int, int]] = []
    for row in range(weights.shape[1]):
        terms: list[tuple[int, int]] = [(ONE_VAR, int(bias[row]))]
        acc = int(bias[row])
        for i, (xv, xval) in enumerate(zip(x_vars, x_values)):
            w = int(weights[i, row])
            terms.append((xv, w))
            acc += int(xval) * w
        acc_var = wb.var(acc, label=f"acc[{row}]")
        wb.cs.assert_equal(lc(*terms), lc((acc_var, 1)), tag=tag)
        pos_bit = range_check_signed(wb, acc_var, acc, acc_bits)
        results.append((acc_var, acc, pos_bit))
    return results
