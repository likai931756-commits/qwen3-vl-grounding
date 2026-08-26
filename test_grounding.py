#!/usr/bin/env python3
"""Qwen3-VL single-image grounding CLI."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence


class GroundingOutputError(ValueError):
    """Raised when model output does not match the grounding contract."""


def extract_json_array(text: str) -> list[Any]:
    """Extract the first JSON array from a model response."""
    if not isinstance(text, str):
        raise GroundingOutputError("Model response must be text containing a JSON array.")

    decoder = json.JSONDecoder()
    saw_array_start = False
    for index, character in enumerate(text):
        if character != "[":
            continue
        saw_array_start = True
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return value

    if saw_array_start:
        raise GroundingOutputError("Model response does not contain a valid JSON array.")
    raise GroundingOutputError("Model response does not contain a JSON array.")


def validate_detections(value: object) -> list[dict[str, object]]:
    """Validate and normalize model detections in the 0..1000 space."""
    if not isinstance(value, list):
        raise GroundingOutputError("Grounding result must be a JSON array.")

    normalized: list[dict[str, object]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise GroundingOutputError(f"Detection {index} must be a JSON object.")

        label = item.get("label")
        if not isinstance(label, str) or not label.strip():
            raise GroundingOutputError(f"Detection {index} must have a non-empty label.")

        bbox = item.get("bbox_2d")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise GroundingOutputError(f"Detection {index} bbox_2d must contain four numbers.")
        if any(
            isinstance(number, bool)
            or not isinstance(number, (int, float))
            or not math.isfinite(number)
            for number in bbox
        ):
            raise GroundingOutputError(f"Detection {index} bbox_2d must contain finite numbers.")

        x1, y1, x2, y2 = (float(number) for number in bbox)
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        clipped = [
            min(1000.0, max(0.0, left)),
            min(1000.0, max(0.0, top)),
            min(1000.0, max(0.0, right)),
            min(1000.0, max(0.0, bottom)),
        ]
        if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
            raise GroundingOutputError(
                f"Detection {index} bbox_2d must have positive area after clipping."
            )
        normalized.append({"label": label.strip(), "bbox_2d": clipped})

    return normalized


def bbox_1000_to_pixel(
    bbox: Sequence[float], width: int, height: int
) -> list[int]:
    """Convert a normalized 0..1000 box into in-bounds pixel coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("Image width and height must be positive.")
    if len(bbox) != 4:
        raise ValueError("Bounding box must contain four coordinates.")

    x1, y1, x2, y2 = (float(number) for number in bbox)
    left = min(width - 1, max(0, math.floor(x1 / 1000.0 * width)))
    top = min(height - 1, max(0, math.floor(y1 / 1000.0 * height)))
    right = min(width - 1, max(0, math.ceil(x2 / 1000.0 * width)))
    bottom = min(height - 1, max(0, math.ceil(y2 / 1000.0 * height)))

    if width > 1 and x2 > x1 and right <= left:
        left = min(left, width - 2)
        right = left + 1
    if height > 1 and y2 > y1 and bottom <= top:
        top = min(top, height - 2)
        bottom = top + 1
    return [left, top, right, bottom]


def build_prompt(target: str) -> str:
    """Build the strict JSON grounding instruction sent to Qwen3-VL."""
    target = target.strip()
    if not target:
        raise ValueError("The target must be a non-empty string.")
    target_json = json.dumps(target, ensure_ascii=False)
    return f"""The target label is the following JSON string: {target_json}.
Locate every object matching that target label in this image.

Return ONLY valid JSON.
The bounding boxes must use normalized coordinates from 0 to 1000.

Format:
[
  {{
    "label": {target_json},
    "bbox_2d": [x1, y1, x2, y2]
  }}
]

Do not explain anything.
Do not use Markdown.
Return [] if no object matching the target label is present."""


def build_messages(image_path: Path, target: str) -> list[dict[str, object]]:
    """Build the multimodal chat message without loading the model."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path.resolve())},
                {"type": "text", "text": build_prompt(target)},
            ],
        }
    ]


def decode_generated_response(processor: Any, inputs: Any, generated_ids: Any) -> str:
    """Remove prompt tokens and decode only newly generated tokens."""
    generated_ids_trimmed = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def run_grounding(
    image_path: Path,
    target: str,
    model_path: Path,
    max_new_tokens: int = 512,
) -> tuple[list[dict[str, object]], str]:
    """Load the local model and ground the requested target."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {image_path}")
    if not model_path.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive.")
    build_prompt(target)

    try:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except ImportError as error:
        raise RuntimeError(
            "Inference dependencies are missing. Install requirements.txt in a "
            "CUDA-enabled Python environment."
        ) from error

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this 4B model but is not available.")

    processor = AutoProcessor.from_pretrained(
        str(model_path), local_files_only=True
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path),
        dtype="auto",
        device_map="auto",
        local_files_only=True,
    )

    messages = build_messages(image_path, target)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    raw_response = decode_generated_response(processor, inputs, generated_ids)
    detections = validate_detections(extract_json_array(raw_response))
    return detections, raw_response


def save_outputs(
    image_path: Path,
    target: str,
    detections: list[dict[str, object]],
    raw_response: str,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Save structured detections and an annotated copy of the image."""
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise RuntimeError(
            "OpenCV and NumPy are required to render grounding results."
        ) from error

    output_dir.mkdir(parents=True, exist_ok=True)
    encoded_image = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(encoded_image, cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Unable to decode image: {image_path}")
    height, width = image.shape[:2]
    enriched: list[dict[str, object]] = []

    for detection in detections:
        bbox = detection["bbox_2d"]
        if not isinstance(bbox, list):
            raise GroundingOutputError("Validated bbox_2d must be a list.")
        bbox_pixel = bbox_1000_to_pixel(bbox, width, height)
        label = str(detection["label"])
        enriched.append(
            {"label": label, "bbox_2d": bbox, "bbox_pixel": bbox_pixel}
        )
        x1, y1, x2, y2 = bbox_pixel
        line_width = max(2, round(min(width, height) / 400))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), line_width)
        font_scale = max(0.5, min(width, height) / 1600.0)
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        text_top = max(text_height + baseline + 4, y1)
        cv2.rectangle(
            image,
            (x1, text_top - text_height - baseline - 4),
            (min(width - 1, x1 + text_width + 6), text_top),
            (0, 255, 0),
            -1,
        )
        cv2.putText(
            image,
            label,
            (x1 + 3, text_top - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    stem = image_path.stem
    json_path = output_dir / f"{stem}_result.json"
    result_path = output_dir / f"{stem}_result.jpg"
    payload = {
        "image": str(image_path.resolve()),
        "image_size": {"width": width, "height": height},
        "target": target,
        "detections": enriched,
        "raw_response": raw_response,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    success, encoded_result = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not success:
        raise OSError(f"Unable to encode result image: {result_path}")
    encoded_result.tofile(str(result_path))
    return json_path, result_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ground one target class in one image with local Qwen3-VL."
    )
    parser.add_argument("--image", type=Path, required=True, help="Input image path")
    parser.add_argument("--target", required=True, help="Object class to locate")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("/data/datasets/hjc_data/weight/Qwen3-VL-4B-Instruct"),
        help="Local Qwen3-VL model directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for JSON and annotated JPEG",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        detections, raw_response = run_grounding(
            image_path=args.image,
            target=args.target,
            model_path=args.model_path,
            max_new_tokens=args.max_new_tokens,
        )
        json_path, result_path = save_outputs(
            image_path=args.image,
            target=args.target.strip(),
            detections=detections,
            raw_response=raw_response,
            output_dir=args.output_dir,
        )
    except (OSError, GroundingOutputError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"Detected {len(detections)} object(s).")
    print(f"JSON: {json_path}")
    print(f"Image: {result_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
