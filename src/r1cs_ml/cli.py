"""Command line interface for r1cs-ml-compiler."""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np

from .compiler import build, choose_value_bits, compile_circuit
from .quant import FixedPointWeights, float_forward, load_onnx_weights, quantize_weights
from .r1cs import P, ConstraintSystem, lc


def _parse_input(text: str) -> np.ndarray:
    return np.array([float(part.strip()) for part in text.split(",")], dtype=np.float64)


def _load_cs(data: dict) -> ConstraintSystem:
    cs = ConstraintSystem()
    for _ in range(data["num_variables"] - 1):
        cs.new_var()
    for row, tag in zip(data["constraints"], data["tags"]):
        cs.add(
            lc(*[(int(k), int(v)) for k, v in row[0].items()]),
            lc(*[(int(k), int(v)) for k, v in row[1].items()]),
            lc(*[(int(k), int(v)) for k, v in row[2].items()]),
            tag=tag,
        )
    return cs


def _load_fp(data: dict) -> FixedPointWeights:
    fd = data["fixed_point"]
    f = fd["frac_bits"]
    return quantize_weights(
        {
            "W1": np.array(fd["W1"], dtype=np.float64) / (1 << f),
            "b1": np.array(fd["b1"], dtype=np.float64) / (1 << (2 * f)),
            "W2": np.array(fd["W2"], dtype=np.float64) / (1 << f),
            "b2": np.array(fd["b2"], dtype=np.float64) / (1 << (2 * f)),
        },
        f,
        fd["value_bits"],
    )


def _choose_fp(onnx_path: Path, frac_bits: int, value_bits: int | None, input_dim: int) -> FixedPointWeights:
    floats = load_onnx_weights(onnx_path)
    if value_bits is not None:
        return quantize_weights(floats, frac_bits, value_bits)
    xs = np.random.default_rng(11).uniform(-2.0, 2.0, (32, input_dim))
    return choose_value_bits(floats, xs, frac_bits=frac_bits)


@click.group()
def main() -> None:
    """Compile tiny fixed-point MLPs to R1CS over the BN254 scalar field."""


@main.command()
@click.option("--onnx", "onnx_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--input", "input_text", default="0.5,-0.25,1.0", show_default=True)
@click.option("--frac-bits", default=8, show_default=True, type=click.IntRange(4, 16))
@click.option("--value-bits", default=None, type=click.IntRange(8, 24))
@click.option("--out", "out_path", type=click.Path(path_type=Path), required=True)
def compile(onnx_path, input_text, frac_bits, value_bits, out_path):
    """Build a circuit and save it as JSON (ready for a SNARK prover)."""
    sample = _parse_input(input_text)
    fp = _choose_fp(onnx_path, frac_bits, value_bits, len(sample))
    circuit = compile_circuit(fp, sample)
    payload = {
        "modulus": str(P),
        "num_variables": circuit.cs.num_variables,
        "constraints": [
            [{str(k): str(v) for k, v in terms.items()} for terms in row]
            for row in circuit.cs.constraints
        ],
        "tags": circuit.cs.tags,
        "output_vars": circuit.output_vars,
        "stats": circuit.stats,
        "fixed_point": {
            "frac_bits": fp.frac_bits,
            "value_bits": fp.value_bits,
            "digest": fp.digest,
            "W1": fp.W1.tolist(),
            "b1": fp.b1.tolist(),
            "W2": fp.W2.tolist(),
            "b2": fp.b2.tolist(),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    click.echo(f"wrote {out_path} ({circuit.stats['total']} constraints, {circuit.cs.num_variables} variables)")


@main.command()
@click.option("--circuit", "circuit_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--input", "input_text", required=True, help="Comma-separated floats")
@click.option("--out", "out_path", type=click.Path(path_type=Path))
def witness(circuit_path, input_text, out_path):
    """Generate and check a witness for the saved circuit."""
    data = json.loads(circuit_path.read_text(encoding="utf-8"))
    cs, fp = _load_cs(data), _load_fp(data)
    fresh_cs, w, _, out_values, _ = build(fp, _parse_input(input_text))
    if cs.constraints != fresh_cs.constraints or cs.num_variables != fresh_cs.num_variables:
        raise click.ClickException("saved circuit does not match the quantized weights")
    ok, failing = cs.check(w)
    result = {
        "witness": [str(v) for v in w],
        "fixed_outputs": out_values,
        "float_outputs": [v / (1 << fp.frac_bits) for v in out_values],
        "valid": ok,
        "failing_constraint": failing,
    }
    if out_path:
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        click.echo(f"wrote {out_path} (valid={ok})")
    else:
        click.echo(json.dumps(result["float_outputs"]))


@main.command()
@click.option("--circuit", "circuit_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--input", "input_text", required=True, help="Comma-separated floats")
def verify(circuit_path, input_text):
    """Check that a freshly generated witness satisfies every constraint."""
    data = json.loads(circuit_path.read_text(encoding="utf-8"))
    cs, fp = _load_cs(data), _load_fp(data)
    _, w, _, out_values, _ = build(fp, _parse_input(input_text))
    ok, failing = cs.check(w)
    click.echo(f"valid={ok} failing_constraint={failing} outputs={out_values}")
    if not ok:
        raise SystemExit(1)


@main.command()
@click.option("--onnx", "onnx_path", type=click.Path(exists=True, path_type=Path), required=True)
def benchmark(onnx_path):
    """Sweep fractional bit widths and report error vs constraint count."""
    floats = load_onnx_weights(onnx_path)
    xs = np.random.default_rng(11).uniform(-2.0, 2.0, (16, 3))
    click.echo("frac_bits  value_bits  constraints  max_abs_error")
    for f in (6, 8, 10, 12):
        fp = choose_value_bits(floats, xs, frac_bits=f)
        circuit = compile_circuit(fp, xs[0])
        err = 0.0
        for x in xs:
            _, outs = circuit.witness_for(x)
            err = max(err, float(np.max(np.abs(circuit.dequantize(outs) - float_forward(floats, x)))))
        click.echo(f"{f:9d}  {fp.value_bits:10d}  {circuit.stats['total']:11d}  {err:13.5f}")


if __name__ == "__main__":
    main()
