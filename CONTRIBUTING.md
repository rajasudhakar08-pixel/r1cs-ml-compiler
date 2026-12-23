# Contributing

Thanks for taking a look! This is a learning-oriented zkML project, and small
improvements are very welcome.

## Getting set up

```bash
python -m venv .venv
source .venv/bin/activate      # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"
pytest -q
```

## Good first contributions

- Add a new ONNX operator or a third layer to the compiler.
- Improve the accuracy/constraint benchmark with more models and seeds.
- Add property-based tests for the gadgets (especially edge cases near bit limits).
- Tighten the README or architecture notes if something was unclear.

## Pull request checklist

- `pytest -q` passes.
- New gadgets come with a test proving both a valid witness and a tampered witness.
- Keep the code readable; this repo is meant to be learned from.
- Use a conventional commit message (`feat:`, `fix:`, `docs:`, `test:`).

Please open an issue first for larger changes so we can agree on the direction.
