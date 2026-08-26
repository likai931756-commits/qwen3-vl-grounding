# Qwen3-VL Single-Image Grounding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and validate a local CLI that grounds one requested object class in one image using Qwen3-VL.

**Architecture:** A single importable CLI module owns prompt construction, inference orchestration, validated JSON parsing, coordinate conversion, and output rendering. Pure functions remain independent of GPU/model loading so their contracts can be tested quickly.

**Tech Stack:** Python 3, PyTorch, Transformers, Pillow, OpenCV, unittest

**Spec:** `docs/superpowers/specs/2026-08-26-qwen3-vl-single-image-grounding-design.md`

## Global Constraints

- Load only `/data/datasets/hjc_data/weight/Qwen3-VL-4B-Instruct/`; do not download a model.
- Support exactly one local image and one target string per invocation.
- Interpret model boxes in a 0～1000 coordinate space.
- Do not add SAM3, OBB, YOLO, batching, training, or a web service.

---

### Task 1: Pure parsing and coordinate contracts

**Files:**
- Create: `tests/test_grounding.py`
- Create: `test_grounding.py`

**Interfaces:**
- Produces: `extract_json_array(text: str) -> list[object]`, `validate_detections(value: object) -> list[dict]`, `bbox_1000_to_pixel(bbox, width, height) -> list[int]`

- [ ] Write tests for fenced/plain JSON, malformed data, reversed/clipped boxes, and hand-calculated pixel conversion.
- [ ] Run `python -m unittest -v tests.test_grounding` and confirm import fails because `test_grounding` is absent.
- [ ] Implement only the pure functions and validation exception messages.
- [ ] Run `python -m unittest -v tests.test_grounding` and confirm all pure-function tests pass.

### Task 2: CLI inference and artifacts

**Files:**
- Modify: `test_grounding.py`
- Modify: `tests/test_grounding.py`
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `README.md`

**Interfaces:**
- Consumes: Task 1 pure functions.
- Produces: `build_prompt(target: str) -> str`, `run_grounding(...) -> tuple[list[dict], str]`, `save_outputs(...) -> tuple[Path, Path]`, and CLI `main() -> int`.

- [ ] Add failing tests for target validation, prompt JSON contract, and output artifact schema/rendering using a temporary image.
- [ ] Run `python -m unittest -v tests.test_grounding` and confirm failures name the missing behavior.
- [ ] Add lazy model imports/loading, trimmed generated-token decoding, artifact saving, CLI options, dependencies, ignore rules, and usage documentation.
- [ ] Run `python -m unittest -v tests.test_grounding`, `python test_grounding.py --help`, and `python -m py_compile test_grounding.py`.

### Task 3: Real-image integration verification

**Files:**
- Generated and ignored: `outputs/20260824143654_IR_result.json`
- Generated and ignored: `outputs/20260824143654_IR_result.jpg`

**Interfaces:**
- Consumes: Task 2 CLI and the local model/image paths.
- Produces: inspectable JSON and annotated JPEG artifacts.

- [ ] Inspect the validation image and select an observable target name.
- [ ] Confirm CUDA, installed Transformers model class, Pillow, and OpenCV availability.
- [ ] Run the CLI against the specified image and local model.
- [ ] Open the JSON and annotated image; verify files are readable and boxes lie inside the image.
- [ ] Run the full test suite once more.

### Task 4: Version-control handoff

**Files:**
- Modify: `progress.md`
- Modify: `task_plan.md`

**Interfaces:**
- Consumes: verified implementation and artifacts.
- Produces: one local commit ready for GitHub push.

- [ ] Review `git diff` and ensure weights, input data, caches, and generated outputs are not staged.
- [ ] Run final `python -m unittest -v tests.test_grounding` and CLI help verification.
- [ ] Commit project files with `git commit -m "feat: add Qwen3-VL single-image grounding"`.
- [ ] Report authentication requirements before attempting the first network push.
