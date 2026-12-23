# Architecture and constraint layout

## Field

All constraints are over the BN254 scalar field:

`P = 21888242871839275222246405745257275088548364400416034343698204186575808495617`

(This is the BN254 scalar field `Fr`, equal to `py_ecc.bn128.curve_order`. An
earlier version used the base field `Fq`, which broke Groth16 coefficient
arithmetic — fixed in 0.3.1.)

Witness variable `w[0]` is the constant `1`. Negative integer coefficients are
stored modulo `P`.

## Variable and witness ordering

For each compiled circuit the witness is built in a single pass:

1. One range-checked signed variable per quantized input.
2. Layer 1 affine accumulators, each with a signed range check whose top bit is
   the non-negativity indicator.
3. ReLU outputs plus unsigned range checks (two constraints per neuron).
4. Exact rescale by `2^frac_bits` (quotient + remainder decomposition).
5. Layer 2 affine accumulators and another exact rescale to produce outputs.

Because `WitnessBuilder` allocates constraint variables and witness values
together, the witness cannot drift out of sync with the circuit.

## Gadgets

| Gadget | Constraints (per value / bit) | Purpose |
|---|---:|---|
| `range_check_unsigned` | 1 boolean + 1 decomposition per bit, + 1 linear | Prove `0 <= v < 2^bits` |
| `range_check_signed` | unsigned check + 1 offset | Prove `|v| <= 2^(bits-1)-1`, return sign bit |
| `relu` | unsigned check + 2 | Prove `q = max(v, 0)` |
| `shift_right_fixed` | signed + unsigned checks + 1 linear | Prove `value = 2^f * q + rem` |
| `affine_layer` | 1 linear + signed check per output | `y = x @ W + b` |

## Soundness notes

- Range checks on inputs, weights (implicitly, via calibration and the model
  digest), and every accumulator prevent silent field wraparound.
- `choose_value_bits` searches for the smallest total bit width that fits the
  calibration inputs; if a later input overflows, witness generation raises
  `OverflowError` rather than wrapping silently.
- The model digest commits to the quantized weights. A prover cannot swap the
  model without changing the digest that a verifier checks.
- ReLU correctness relies on the shifted decomposition being canonical: since
  all bits are boolean and their weighted sum equals `v + 2^(bits-1)`, the top
  bit is 1 exactly when `v >= 0`.

## Known limitations

- Only MatMul / Add / Relu two-layer MLPs are supported (no convolutions,
  normalization layers, or general activation functions).
- `value_bits` is global across a layer; per-channel scales would reduce
  constraint count on larger models.
- Constraint count scales linearly with bit width; for deep models you would
  want lookup arguments or a richer proving system.
- No proof system yet — that is the next project.
