# r1cs-ml-compiler

[![CI](https://github.com/rajasudhakar08-pixel/r1cs-ml-compiler/actions/workflows/ci.yml/badge.svg)](https://github.com/rajasudhakar08-pixel/r1cs-ml-compiler/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

Compile a small fixed-point ONNX neural network into an **R1CS constraint system**
over the BN254 scalar field, with witness generation and constraint checking.

This is the third project in a series where I work my way up to verifiable AI.
The first two were a [finite-field learning log](https://github.com/rajasudhakar08-pixel/zkml-field-notes)
and an [int8 quantization playground](https://github.com/rajasudhakar08-pixel/onnx-int8-playground).
Here I finally stop sketching and produce real constraints you can hand to a
SNARK prover.

## Why fixed point?

ZK circuits work over a prime field, so floating point is out. Every activation
and weight is quantized with a shared scale `2^frac_bits`, and biases use
`2^(2 * frac_bits)`. Layer outputs are rescaled with an exact bit decomposition
(`value = 2^f * q + rem`, `0 <= rem < 2^f`) instead of an ambiguous rounding
step, which keeps the circuit small and deterministic.

Every signed value is range-checked via bit decomposition plus booleanity
constraints (`b * b = b`). ReLU is encoded with the top bit of the shifted
signed decomposition as the non-negativity indicator, costing two extra
constraints per neuron.

## Supported ONNX subgraph

`MatMul -> Add -> Relu -> MatMul -> Add` with initializers `W1, b1, W2, b2`.
That covers a two-layer MLP, enough to make the constraint/accuracy tradeoff
visible without hiding the math behind a giant compiler.

## Install

```bash
pip install -e ".[dev]"
```

## Quick start

```bash
r1cs-ml compile --onnx model.onnx --out circuit.json
r1cs-ml verify --circuit circuit.json --input "0.5,-0.25,1.0"
r1cs-ml witness --circuit circuit.json --input "0.5,-0.25,1.0" --out witness.json
r1cs-ml benchmark --onnx model.onnx
```

Or from Python:

```python
import numpy as np
from r1cs_ml import choose_value_bits, compile_circuit, load_onnx_weights

floats = load_onnx_weights("model.onnx")
calibration = np.random.default_rng(11).uniform(-2, 2, (32, 3))
fp = choose_value_bits(floats, calibration, frac_bits=8)
circuit = compile_circuit(fp, calibration[0])

witness, outputs = circuit.witness_for(calibration[0])
assert circuit.cs.check(witness)[0]
print(circuit.stats)
```

`circuit.json` contains the full sparse R1CS rows, variable count, output
variable indices, quantized weights, and a SHA-256 digest of the model. It is
the input format used by
[groth16-ml-prover](https://github.com/rajasudhakar08-pixel/groth16-ml-prover).

## Measured tradeoff

On the bundled example MLP (`3 -> 4 -> 2`, 16 inputs in `[-2, 2]`):

| `frac_bits` | `value_bits` | constraints | max abs error vs float |
|---:|---:|---:|---:|
| 6 | 9 | 393 | 0.04102 |
| 8 | 11 | 463 | 0.01229 |
| 10 | 13 | 533 | 0.00338 |
| 12 | 15 | 603 | 0.00094 |

Most constraints come from bit decomposition and booleanity checks, not from
the matrix multiplications. That is the main thing I wanted to measure.

## Design notes

See [docs/architecture.md](docs/architecture.md) for the constraint layout,
soundness notes, and known limitations.

**Not production cryptography.** This compiler builds and checks constraint
systems; it does not generate proofs, and it has not been audited. Use it to
learn, experiment, and benchmark — not to secure funds.

## License

MIT — see [LICENSE](LICENSE).
