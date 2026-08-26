# Task Plan

## Goal
Implement, test, and locally commit Qwen3-VL single-image grounding.

## Phases
- [x] Design approved and implementation plan written
- [x] Pure parsing and coordinate contracts
- [x] CLI inference and artifact generation
- [x] Real-image integration verification
- [x] Final verification and local commit

## Current Phase
Complete.

## Errors Encountered
- `pytest` command was unavailable before the RED test could import production code. Switched tests to standard-library `unittest` so validation remains offline and dependency-free.
- Initial unittest discovery treated `tests/test_grounding.py` as top-level `test_grounding`, causing a circular import. Added `tests/__init__.py` and invoke it as `tests.test_grounding`.
- Pillow 9.0 rejects `textbbox` for its default bitmap font. Use its compatible `textsize` API and retain the label background.
- Container Pillow 12 removes `textsize`; use `textbbox` first and fall back to `textsize` only for old Pillow bitmap fonts.
- The expected runtime was not in host Conda; it was found at `/data/miniconda3/envs/hjc` inside `gk-train` and reused without installing packages.
