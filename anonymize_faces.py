#!/usr/bin/env python3
"""
anonymize_faces.py — quick face-anonymization pass for a single video.

Detects faces per frame with OpenCV 5.x's YuNet face detector
(`cv2.FaceDetectorYN`, ~340 KB ONNX model) and replaces the face region
with a heavy Gaussian blur. The model is auto-downloaded from the official
OpenCV Zoo mirror on first run and cached next to the script; subsequent
runs work fully offline.

Typical use:
    python anonymize_faces.py \
        --input  video.mp4 \
        --output video_anon.mp4

Notes:
- YuNet detects frontal and small faces well at 1080p. Side-profile or
  heavily occluded faces may still be missed.
- For long videos where the camera is mostly static, raising
  `--every-n-frames` reuses the previous detection and is much faster.
- Output codec is `mp4v` by default (broadly readable). Pass `--codec avc1`
  for H.264 if your player prefers it; this needs the system to have the
  matching fourcc available.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


# Official OpenCV Zoo mirror, single ONNX file, ~340 KB.
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_CACHE = SCRIPT_DIR / "face_detection_yunet_2023mar.onnx"

Box = Tuple[int, int, int, int]  # (x, y, w, h) in pixel coordinates


def _ensure_model() -> Path:
    """Return a local path to the YuNet ONNX model, downloading it on first use."""
    if MODEL_CACHE.exists() and MODEL_CACHE.stat().st_size > 100_000:
        return MODEL_CACHE
    print(f"Downloading YuNet face-detection model from {YUNET_URL}", flush=True)
    print(f"  -> {MODEL_CACHE}", flush=True)
    try:
        with urllib.request.urlopen(YUNET_URL, timeout=60) as resp:
            data = resp.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"Could not download YuNet model ({exc}). "
            f"Place the ONNX manually at {MODEL_CACHE}."
        ) from exc
    if len(data) < 100_000:
        raise RuntimeError(
            f"Downloaded model is suspiciously small ({len(data)} bytes); "
            f"check the URL or your network."
        )
    MODEL_CACHE.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()[:16]
    print(f"  cached {len(data):,} bytes  sha256={digest}", flush=True)
    return MODEL_CACHE


def get_face_detector(width: int, height: int) -> cv2.FaceDetectorYN:
    """Build a YuNet face detector sized to the given frame dimensions."""
    model_path = _ensure_model()
    detector = cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (width, height),
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=50,
    )
    if detector is None:
        raise RuntimeError(f"Failed to construct FaceDetectorYN from {model_path}")
    return detector


def detect_faces(detector: cv2.FaceDetectorYN, frame_bgr: np.ndarray) -> List[Box]:
    """Return a list of (x, y, w, h) boxes for faces in the frame."""
    _, raw = detector.detect(frame_bgr)
    if raw is None:
        return []
    boxes: List[Box] = []
    for row in raw:
        # YuNet returns rows of 15 values: x, y, w, h, then 10 landmarks,
        # then the score in the last column.
        x, y, w, h = (int(v) for v in row[:4])
        boxes.append((x, y, w, h))
    return boxes


def blur_boxes(frame_bgr: np.ndarray, boxes: List[Box], blur_k: int) -> np.ndarray:
    """Replace the region inside each box (with a small padding) by a heavy blur."""
    if not boxes:
        return frame_bgr
    out = frame_bgr
    h, w = out.shape[:2]
    k = blur_k if blur_k % 2 == 1 else blur_k + 1
    for (x, y, bw, bh) in boxes:
        pad = int(0.20 * max(bw, bh))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + bw + pad)
        y1 = min(h, y + bh + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def anonymize_video(
    input_path: Path,
    output_path: Path,
    detector: cv2.FaceDetectorYN,
    blur_k: int = 51,
    every_n_frames: int = 1,
    codec: str = "mp4v",
    progress_every: int = 100,
) -> dict:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output writer: {output_path}")

    last_boxes: List[Box] = []
    n_written = 0
    n_with_face = 0
    t0 = time.time()
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % every_n_frames == 0:
                last_boxes = detect_faces(detector, frame)
            if last_boxes:
                n_with_face += 1
            out = blur_boxes(frame, last_boxes, blur_k)
            writer.write(out)
            n_written += 1
            i += 1
            if progress_every and (i % progress_every == 0):
                elapsed = time.time() - t0
                fps_now = i / max(elapsed, 1e-6)
                pct = 100.0 * i / max(n_frames, 1)
                print(
                    f"  frame {i}/{n_frames} ({pct:5.1f}%)  "
                    f"{fps_now:5.1f} fps  faces={len(last_boxes)}",
                    flush=True,
                )
    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - t0
    return {
        "input": str(input_path),
        "output": str(output_path),
        "fps_in": fps,
        "width": width,
        "height": height,
        "n_frames": n_written,
        "n_frames_with_face_detected": n_with_face,
        "elapsed_sec": round(elapsed, 2),
        "throughput_fps": round(n_written / max(elapsed, 1e-6), 2),
        "blur_k": blur_k,
        "detection_every_n_frames": every_n_frames,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Anonymize faces in a video by heavy Gaussian blur.",
    )
    p.add_argument("--input", required=True, type=Path, help="Input video path")
    p.add_argument("--output", required=True, type=Path, help="Output video path")
    p.add_argument(
        "--blur-k",
        type=int,
        default=51,
        help="Gaussian blur kernel size (odd, default 51). Higher = stronger anonymization.",
    )
    p.add_argument(
        "--every-n-frames",
        type=int,
        default=1,
        help="Run face detection every N frames and reuse the boxes in between (default 1 = every frame).",
    )
    p.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC codec for the output container (default mp4v).",
    )
    p.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional path to write a JSON run summary.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        print(f"Input not found: {args.input}", file=sys.stderr)
        return 2

    # Build the detector sized to the input frame so YuNet is internally
    # consistent about its (width, height) assumption.
    cap_probe = cv2.VideoCapture(str(args.input))
    if not cap_probe.isOpened():
        print(f"Could not open input: {args.input}", file=sys.stderr)
        return 2
    width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_probe.release()

    detector = get_face_detector(width, height)
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print(
        f"frame={width}x{height}  blur_k={args.blur_k}  "
        f"detect_every={args.every_n_frames}  codec={args.codec}",
        flush=True,
    )
    summary = anonymize_video(
        input_path=args.input,
        output_path=args.output,
        detector=detector,
        blur_k=args.blur_k,
        every_n_frames=args.every_n_frames,
        codec=args.codec,
    )
    for k, v in summary.items():
        print(f"  {k}: {v}")
    if args.summary_json is not None:
        import json
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  summary_json: {args.summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
