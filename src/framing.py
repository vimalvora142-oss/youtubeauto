"""Smart shot-aware 9:16 video reframing so people & key subjects never get cut off."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import requests

from src.config import ASSETS_DIR

YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_MODEL_PATH = ASSETS_DIR / "models" / "face_detection_yunet_2023mar.onnx"


@dataclass
class ShotSegment:
    start_idx: int
    end_idx: int  # exclusive
    mode: str  # "vertical_fit", "track_crop", or "cinema_fit"


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1, (ax1 - ax0) * (ay1 - ay0))
    area_b = max(1, (bx1 - bx0) * (by1 - by0))
    return inter / float(area_a + area_b - inter)


def _merge_boxes(
    boxes: list[tuple[int, int, int, int]],
    iou_thresh: float = 0.35,
) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return []
    sorted_boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for box in sorted_boxes:
        if all(_iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept


def expand_face_to_person_box(
    fx: int,
    fy: int,
    fw: int,
    fh: int,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """Expand a face bounding box to include ears, shoulders, and headroom."""
    px0 = max(0, int(round(fx - 0.85 * fw)))
    py0 = max(0, int(round(fy - 0.55 * fh)))
    px1 = min(frame_w, int(round(fx + 1.85 * fw)))
    py1 = min(frame_h, int(round(fy + 2.60 * fh)))
    return (px0, py0, px1, py1)


def compute_clamped_crop_x(
    target_cx: float,
    union_x0: int | None,
    union_x1: int | None,
    crop_w: int,
    src_w: int,
) -> int:
    """Compute crop X so target center & detected person box fit cleanly inside [0, src_w]."""
    max_x = max(0, src_w - crop_w)
    x0 = int(round(target_cx - crop_w / 2.0))
    x0 = max(0, min(max_x, x0))
    if union_x0 is not None and union_x1 is not None and (union_x1 - union_x0) <= crop_w:
        if union_x0 < x0:
            x0 = max(0, union_x0)
        if union_x1 > x0 + crop_w:
            x0 = min(max_x, union_x1 - crop_w)
    return x0


def choose_shot_framing_mode(
    person_boxes_per_frame: Sequence[list[tuple[int, int, int, int]]],
    src_w: int,
    src_h: int,
) -> str:
    """Decide whether a shot fits cleanly in a 9:16 tracked crop or needs cinema wide-fit."""
    if src_w / max(src_h, 1) <= 0.72:
        return "vertical_fit"

    crop_w = int(round(src_h * 9.0 / 16.0))
    detected_spans: list[int] = []
    for boxes in person_boxes_per_frame:
        if not boxes:
            continue
        ux0 = min(b[0] for b in boxes)
        ux1 = max(b[2] for b in boxes)
        detected_spans.append(ux1 - ux0)

    if len(detected_spans) < max(2, int(len(person_boxes_per_frame) * 0.18)):
        # No clear single person (e.g. wide B-roll, slides, UI, gameplay) -> keep full scene uncut
        return "cinema_fit"

    p85_span = float(np.percentile(detected_spans, 85))
    if p85_span <= crop_w * 0.94:
        return "track_crop"
    return "cinema_fit"


def _ensure_yunet_model() -> Path | None:
    if YUNET_MODEL_PATH.exists() and YUNET_MODEL_PATH.stat().st_size > 100_000:
        return YUNET_MODEL_PATH
    try:
        YUNET_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(YUNET_MODEL_URL, timeout=20)
        resp.raise_for_status()
        YUNET_MODEL_PATH.write_bytes(resp.content)
        return YUNET_MODEL_PATH
    except Exception:
        return None


class _FaceDetector:
    """Neural YuNet face detector (OpenCV 4.10+ & 5.x) with graceful Haar fallback."""

    def __init__(self, input_w: int, input_h: int) -> None:
        self.yunet = None
        self.frontal = None
        self.profile = None

        model_path = _ensure_yunet_model()
        if model_path is not None and hasattr(cv2, "FaceDetectorYN"):
            self.yunet = cv2.FaceDetectorYN.create(
                str(model_path), "", (input_w, input_h), 0.65, 0.3, 12
            )
            return

        cascade_cls = getattr(cv2, "CascadeClassifier", None)
        if cascade_cls is not None:
            cascades_dir = Path(cv2.data.haarcascades)
            self.frontal = cascade_cls(str(cascades_dir / "haarcascade_frontalface_default.xml"))
            self.profile = cascade_cls(str(cascades_dir / "haarcascade_profileface.xml"))

    def detect(
        self,
        bgr_small: np.ndarray,
        gray_small: np.ndarray,
        scale_back: float,
        frame_w: int,
        frame_h: int,
    ) -> list[tuple[int, int, int, int]]:
        raw_faces: list[tuple[int, int, int, int]] = []

        if self.yunet is not None:
            h, w = bgr_small.shape[:2]
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(bgr_small)
            if faces is not None:
                for row in faces:
                    fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    if fw > 4 and fh > 4:
                        raw_faces.append(
                            (
                                int(fx * scale_back),
                                int(fy * scale_back),
                                int((fx + fw) * scale_back),
                                int((fy + fh) * scale_back),
                            )
                        )
        elif self.frontal is not None and self.profile is not None:
            min_sz = (max(20, int(gray_small.shape[0] * 0.08)), max(20, int(gray_small.shape[0] * 0.08)))
            for x, y, w, h in self.frontal.detectMultiScale(gray_small, 1.12, 5, minSize=min_sz):
                raw_faces.append(
                    (int(x * scale_back), int(y * scale_back), int((x + w) * scale_back), int((y + h) * scale_back))
                )
            for x, y, w, h in self.profile.detectMultiScale(gray_small, 1.12, 5, minSize=min_sz):
                raw_faces.append(
                    (int(x * scale_back), int(y * scale_back), int((x + w) * scale_back), int((y + h) * scale_back))
                )

        merged = _merge_boxes(raw_faces, iou_thresh=0.32)
        return [
            expand_face_to_person_box(b[0], b[1], b[2] - b[0], b[3] - b[1], frame_w, frame_h)
            for b in merged
        ]


def _analyze_clip(
    input_path: Path,
    src_w: int,
    src_h: int,
    fps: float,
) -> tuple[list[ShotSegment], list[list[tuple[int, int, int, int]]]]:
    """Scan clip for shot boundaries and per-frame person safety boxes."""
    detect_w = 480
    scale_back = src_w / float(detect_w)
    detect_h = max(16, int(round(src_h / scale_back)))
    sample_step = max(1, int(round(fps / 10.0)))
    min_shot_frames = max(6, int(round(fps * 0.45)))

    detector = _FaceDetector(detect_w, detect_h)
    all_boxes: list[list[tuple[int, int, int, int]]] = []
    cut_indices: list[int] = [0]
    prev_hist: np.ndarray | None = None
    prev_gray_tiny: np.ndarray | None = None
    last_boxes: list[tuple[int, int, int, int]] = []

    cap = cv2.VideoCapture(str(input_path))
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            small = cv2.resize(frame, (detect_w, detect_h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            tiny = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)

            is_cut = False
            if prev_hist is not None and prev_gray_tiny is not None and (idx - cut_indices[-1]) >= min_shot_frames:
                corr = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                mad = float(np.mean(cv2.absdiff(prev_gray_tiny, tiny)))
                if corr < 0.72 or mad > 28.0:
                    is_cut = True
                    cut_indices.append(idx)

            if is_cut or idx % sample_step == 0:
                last_boxes = detector.detect(small, gray, scale_back, src_w, src_h)

            all_boxes.append(last_boxes)
            prev_hist = hist
            prev_gray_tiny = tiny
            idx += 1
    finally:
        cap.release()

    total_frames = len(all_boxes)
    if total_frames == 0:
        return [], []

    cut_indices.append(total_frames)
    shots: list[ShotSegment] = []
    for i in range(len(cut_indices) - 1):
        s_idx, e_idx = cut_indices[i], cut_indices[i + 1]
        mode = choose_shot_framing_mode(all_boxes[s_idx:e_idx], src_w, src_h)
        shots.append(ShotSegment(start_idx=s_idx, end_idx=e_idx, mode=mode))

    return shots, all_boxes


def _punch_zoom_factor(t_sec: float, punch_times: Sequence[float]) -> float:
    """Return subtle crisp punch-zoom scale (1.0 -> 1.07 -> 1.0) only around key SFX/meme hits."""
    best = 1.0
    for pt in punch_times:
        dt = t_sec - pt
        if 0.0 <= dt <= 0.36:
            zoom = 1.0 + 0.07 * math.sin(math.pi * (dt / 0.36))
            if zoom > best:
                best = zoom
    return best


def _render_cinema_fit_frame(
    frame: np.ndarray,
    fg_crop_bounds: tuple[int, int, int, int] | None,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Place wide multi-person or full scene uncut inside a sleek blurred 9:16 cinema canvas."""
    bg_tiny = cv2.resize(frame, (135, 240), interpolation=cv2.INTER_AREA)
    bg_blur = cv2.GaussianBlur(bg_tiny, (21, 21), 0)
    canvas = cv2.resize(bg_blur, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    canvas = (canvas.astype(np.float32) * 0.34).astype(np.uint8)

    if fg_crop_bounds is not None:
        x0, y0, x1, y1 = fg_crop_bounds
        fg_src = frame[y0:y1, x0:x1]
    else:
        fg_src = frame

    fh, fw = fg_src.shape[:2]
    fg_w = target_w - 36
    fg_h = int(round(fh * (fg_w / float(max(1, fw)))))
    max_fg_h = 960
    if fg_h > max_fg_h:
        fg_h = max_fg_h
        fg_w = int(round(fw * (fg_h / float(max(1, fh)))))

    fg_resized = cv2.resize(fg_src, (fg_w, fg_h), interpolation=cv2.INTER_LANCZOS4)
    x_pos = (target_w - fg_w) // 2
    y_pos = max(300, (target_h - fg_h) // 2 - 45)

    shadow_pad = 8
    sy0 = max(0, y_pos - shadow_pad)
    sy1 = min(target_h, y_pos + fg_h + shadow_pad)
    sx0 = max(0, x_pos - shadow_pad)
    sx1 = min(target_w, x_pos + fg_w + shadow_pad)
    canvas[sy0:sy1, sx0:sx1] = (canvas[sy0:sy1, sx0:sx1].astype(np.float32) * 0.45).astype(np.uint8)

    canvas[y_pos : y_pos + fg_h, x_pos : x_pos + fg_w] = fg_resized
    cv2.rectangle(canvas, (x_pos - 1, y_pos - 1), (x_pos + fg_w, y_pos + fg_h), (210, 215, 225), 2)
    return canvas


def reframe_video_smart(
    *,
    input_path: Path,
    output_path: Path,
    punch_times: Sequence[float] = (),
    target_w: int = 1080,
    target_h: int = 1920,
) -> tuple[Path, float, float]:
    """Reframe clip into crisp 1080x1920 9:16 with subject tracking & zero cut-offs."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for framing: {input_path}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    out_fps = 60.0 if src_fps >= 50.0 else max(24.0, min(30.0, round(src_fps, 2)))

    shots, all_boxes = _analyze_clip(input_path, src_w, src_h, src_fps)
    total_frames = len(all_boxes)
    if total_frames == 0:
        raise RuntimeError("Source clip contained 0 video frames.")

    duration_sec = total_frames / src_fps
    crop_w = min(src_w, int(round(src_h * 9.0 / 16.0)))

    frame_modes: list[str] = ["cinema_fit"] * total_frames
    shot_fg_bounds: dict[int, tuple[int, int, int, int] | None] = {}
    smooth_cx = src_w / 2.0
    frame_targets: list[tuple[float, int | None, int | None]] = [(smooth_cx, None, None)] * total_frames

    for shot in shots:
        shot_boxes = [b for frame_b in all_boxes[shot.start_idx : shot.end_idx] for b in frame_b]
        if shot.mode == "cinema_fit" and shot_boxes:
            ux0 = min(b[0] for b in shot_boxes)
            ux1 = max(b[2] for b in shot_boxes)
            pad_x = int(round((ux1 - ux0) * 0.18))
            fx0 = max(0, ux0 - pad_x)
            fx1 = min(src_w, ux1 + pad_x)
            min_w = min(src_w, int(round(src_h * 1.25)))
            if (fx1 - fx0) < min_w:
                mid = (fx0 + fx1) // 2
                fx0 = max(0, min(src_w - min_w, mid - min_w // 2))
                fx1 = fx0 + min_w
            shot_fg_bounds[shot.start_idx] = (fx0, 0, fx1, src_h)
        else:
            shot_fg_bounds[shot.start_idx] = None

        first_boxes = next((b for b in all_boxes[shot.start_idx : shot.end_idx] if b), [])
        if first_boxes:
            smooth_cx = (min(b[0] for b in first_boxes) + max(b[2] for b in first_boxes)) / 2.0
        else:
            smooth_cx = src_w / 2.0

        for idx in range(shot.start_idx, shot.end_idx):
            frame_modes[idx] = shot.mode
            boxes = all_boxes[idx]
            if boxes:
                ux0 = min(b[0] for b in boxes)
                ux1 = max(b[2] for b in boxes)
                raw_cx = (ux0 + ux1) / 2.0
                if abs(raw_cx - smooth_cx) > src_w * 0.025:
                    smooth_cx = 0.86 * smooth_cx + 0.14 * raw_cx
                frame_targets[idx] = (smooth_cx, ux0, ux1)
            else:
                frame_targets[idx] = (smooth_cx, None, None)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{target_w}x{target_h}",
        "-r",
        f"{src_fps:.4f}",
        "-i",
        "-",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        f"fps={out_fps:.2f},eq=contrast=1.04:saturation=1.08,unsharp=5:5:0.35:5:5:0.0",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "14",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(output_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    cap = cv2.VideoCapture(str(input_path))
    active_fg_bounds: tuple[int, int, int, int] | None = None
    shot_starts = {s.start_idx for s in shots}

    try:
        idx = 0
        while idx < total_frames:
            ok, frame = cap.read()
            if not ok:
                break

            if idx in shot_starts:
                active_fg_bounds = shot_fg_bounds.get(idx)

            mode = frame_modes[idx]
            t_sec = idx / src_fps
            zoom = _punch_zoom_factor(t_sec, punch_times)

            if mode == "vertical_fit":
                out_frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            elif mode == "track_crop":
                cx, ux0, ux1 = frame_targets[idx]
                # Subtle continuous Ken Burns push-in (1.00 -> 1.04) keeps the visual dynamic
                micro_zoom = 1.0 + 0.04 * ((idx % max(1, int(round(src_fps * 6)))) / float(max(1, int(round(src_fps * 6)))))
                eff_zoom = max(zoom, micro_zoom)
                zw = max(120, int(round(crop_w / eff_zoom)))
                zh = max(214, int(round(src_h / eff_zoom)))
                x0 = compute_clamped_crop_x(cx, ux0, ux1, zw, src_w)
                y0 = max(0, min(src_h - zh, int(round((src_h - zh) * 0.25))))
                cropped = frame[y0 : y0 + zh, x0 : x0 + zw]
                out_frame = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
            else:
                out_frame = _render_cinema_fit_frame(frame, active_fg_bounds, target_w, target_h)

            progress = min(1.0, max(0.0, (idx + 1) / float(total_frames)))
            cv2.rectangle(out_frame, (0, 0), (target_w, 6), (25, 25, 32), -1)
            cv2.rectangle(out_frame, (0, 0), (max(1, int(round(target_w * progress))), 6), (0, 220, 255), -1)

            proc.stdin.write(out_frame.tobytes())
            idx += 1
    finally:
        cap.release()
        proc.stdin.close()

    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
        err_tail = stderr_bytes.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(f"FFmpeg framing render failed ({ret}): {err_tail}")

    return output_path, duration_sec, out_fps
