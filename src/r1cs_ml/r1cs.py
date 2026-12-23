"""Minimal rank-1 constraint system (R1CS) over the BN254 scalar field.

A constraint is a triple (A, B, C) of sparse linear combinations such that

    (A · w) * (B · w) = (C · w)   mod P

where w[0] is always the constant 1. This is the same shape Groth16 and
Marlin consume, so keeping the representation clean here matters later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# BN254 scalar field (Fr = bn128 curve order). Do NOT use the base field Fq here:
# Groth16 arithmetic happens in Fr, so R1CS coefficients must be reduced mod Fr.
P = 21888242871839275222246405745257275088548364400416034343698204186575808495617
ONE_VAR = 0

LinearComb = dict[int, int]


def lc(*terms: tuple[int, int]) -> LinearComb:
    """Build a linear combination from (variable, coefficient) pairs."""
    out: LinearComb = {}
    for var, coeff in terms:
        out[var] = (out.get(var, 0) + coeff) % P
    return {var: c for var, c in out.items() if c}


def eval_lc(terms: LinearComb, witness: list[int], modulus: int = P) -> int:
    return sum((coeff * witness[var]) for var, coeff in terms.items()) % modulus


@dataclass
class ConstraintSystem:
    """Accumulates R1CS rows while allocating witness variables."""

    num_variables: int = 1
    constraints: list[tuple[LinearComb, LinearComb, LinearComb]] = field(default_factory=list)
    labels: list[str] = field(default_factory=lambda: ["ONE"])
    tags: list[str] = field(default_factory=list)

    def new_var(self, label: str = "") -> int:
        idx = self.num_variables
        self.num_variables += 1
        self.labels.append(label or f"v{idx}")
        return idx

    def add(
        self,
        a: LinearComb,
        b: LinearComb,
        c: LinearComb,
        tag: str = "generic",
    ) -> int:
        row = (
            {k: v % P for k, v in a.items() if v % P},
            {k: v % P for k, v in b.items() if v % P},
            {k: v % P for k, v in c.items() if v % P},
        )
        self.constraints.append(row)
        self.tags.append(tag)
        return len(self.constraints) - 1

    def assert_equal(self, left: LinearComb, right: LinearComb, tag: str = "linear") -> int:
        """Constrain left == right via (left) * (1) = (right)."""
        return self.add(left, {ONE_VAR: 1}, right, tag=tag)

    def check(self, witness: list[int], modulus: int = P) -> tuple[bool, int | None]:
        """Return (ok, first_failing_constraint_index)."""
        if len(witness) != self.num_variables:
            raise ValueError(f"witness length {len(witness)} != {self.num_variables}")
        for i, (a, b, c) in enumerate(self.constraints):
            if (eval_lc(a, witness, modulus) * eval_lc(b, witness, modulus)) % modulus != eval_lc(
                c, witness, modulus
            ):
                return False, i
        return True, None

    def constraint_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for tag in self.tags:
            counts[tag] = counts.get(tag, 0) + 1
        counts["total"] = len(self.constraints)
        return counts
