# Changelog

All notable changes to this project are documented here.

## [0.3.0] - 2026-12-23

### Added

- R1CS constraint system over the BN254 scalar field with sparse linear combinations.
- Reusable gadgets: signed/unsigned range checks, ReLU, exact fixed-point rescale, affine layers.
- Quantized ONNX MLP loader and automatic bit-width selection by calibration.
- `compile`, `witness`, `verify`, and `benchmark` CLI commands.
- JSON circuit artifact with quantized weights and SHA-256 model digest.
- Test suite (21 tests), CI workflow, contribution guide, and architecture notes.
