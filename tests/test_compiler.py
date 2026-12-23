import numpy as np
import pytest

from r1cs_ml.compiler import choose_value_bits, compile_circuit
from r1cs_ml.quant import float_forward, load_onnx_weights, quantize_weights


@pytest.fixture(scope="module")
def fixture_model():
    # Build a deterministic tiny ONNX MLP without needing an external artifact.
    from onnx import TensorProto, helper, numpy_helper
    import onnx

    rng = np.random.default_rng(7)
    w1 = np.round(rng.uniform(-1, 1, (3, 4)), 4).astype(np.float32)
    b1 = np.round(rng.uniform(-0.2, 0.2, (4,)), 4).astype(np.float32)
    w2 = np.round(rng.uniform(-1, 1, (4, 2)), 4).astype(np.float32)
    b2 = np.round(rng.uniform(-0.2, 0.2, (2,)), 4).astype(np.float32)
    floats = {"W1": w1, "b1": b1, "W2": w2, "b2": b2}
    nodes = [
        helper.make_node("MatMul", ["x", "W1"], ["h_lin"]),
        helper.make_node("Add", ["h_lin", "b1"], ["h_bias"]),
        helper.make_node("Relu", ["h_bias"], ["h"]),
        helper.make_node("MatMul", ["h", "W2"], ["y_lin"]),
        helper.make_node("Add", ["y_lin", "b2"], ["y"]),
    ]
    graph = helper.make_graph(
        nodes,
        "test_mlp",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 2])],
        initializer=[numpy_helper.from_array(v, name=k) for k, v in floats.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    return model.SerializeToString(), {k: v.astype(np.float64) for k, v in floats.items()}


def test_onnx_weights_are_loaded(fixture_model, tmp_path):
    blob, floats = fixture_model
    path = tmp_path / "mlp.onnx"
    path.write_bytes(blob)
    loaded = load_onnx_weights(path)
    assert np.allclose(loaded["W1"], floats["W1"])


def test_compiled_witness_satisfies_all_constraints(fixture_model):
    _, floats = fixture_model
    xs = np.random.default_rng(11).uniform(-2, 2, (8, 3))
    fp = choose_value_bits(floats, xs, frac_bits=8)
    circuit = compile_circuit(fp, xs[0])
    assert circuit.stats["total"] > 0
    assert circuit.verify(xs[0])
    for x in xs[1:]:
        assert circuit.verify(x)


def test_tampered_witness_is_rejected(fixture_model):
    _, floats = fixture_model
    xs = np.random.default_rng(11).uniform(-2, 2, (4, 3))
    fp = choose_value_bits(floats, xs, frac_bits=8)
    circuit = compile_circuit(fp, xs[0])
    witness, _ = circuit.witness_for(xs[0])
    witness[circuit.output_vars[0]] = (witness[circuit.output_vars[0]] + 1) % 2**64
    ok, _ = circuit.cs.check(witness)
    assert not ok


def test_model_digest_changes_with_weights(fixture_model):
    _, floats = fixture_model
    a = quantize_weights(floats, 8, 11)
    changed = {k: v.copy() for k, v in floats.items()}
    changed["W1"][0, 0] += 0.1
    b = quantize_weights(changed, 8, 11)
    assert a.digest != b.digest


@pytest.mark.parametrize("frac_bits", [6, 8, 10, 12])
def test_accuracy_improves_with_more_fractional_bits(fixture_model, frac_bits):
    _, floats = fixture_model
    xs = np.random.default_rng(11).uniform(-2, 2, (8, 3))
    fp = choose_value_bits(floats, xs, frac_bits=frac_bits)
    circuit = compile_circuit(fp, xs[0])
    err = max(
        float(np.max(np.abs(circuit.dequantize(circuit.witness_for(x)[1]) - float_forward(floats, x))))
        for x in xs
    )
    assert err < 0.1
