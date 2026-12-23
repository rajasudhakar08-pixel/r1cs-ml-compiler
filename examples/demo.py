"""Small end-to-end demo: compile a model, generate a witness, check it."""

from __future__ import annotations

import numpy as np

from r1cs_ml import choose_value_bits, compile_circuit, float_forward, load_onnx_weights


def main(onnx_path: str = "model.onnx") -> None:
    floats = load_onnx_weights(onnx_path)
    xs = np.random.default_rng(11).uniform(-2.0, 2.0, (8, 3))
    fp = choose_value_bits(floats, xs, frac_bits=8)
    circuit = compile_circuit(fp, xs[0])
    witness, outputs = circuit.witness_for(xs[0])
    ok, failing = circuit.cs.check(witness)
    print("constraints:", circuit.stats["total"])
    print("variables:", circuit.cs.num_variables)
    print("witness valid:", ok, "first failing:", failing)
    print("float output:", float_forward(floats, xs[0]))
    print("circuit output:", circuit.dequantize(outputs))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("onnx", nargs="?", default="model.onnx")
    main(parser.parse_args().onnx)
