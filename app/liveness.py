# app/liveness.py
# Passive liveness + Blink anti-spoofing (MediaPipe EAR or edge-variance fallback)

from __future__ import annotations
from typing import Deque, Tuple, Dict, Any
from collections import deque
import time

import cv2
import numpy as np

# ---------------- Basic liveness (sharpness + motion + optical flow) ----------------

_FLOW_SIZE = (128, 128)

def sharpness_laplacian(img_bgr: np.ndarray) -> float:
    """Laplacian variance: higher => sharper."""
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())

def update_motion(buffer: Deque[Tuple[int, int]], center: Tuple[int, int], maxlen: int = 30) -> float:
    """Track center positions and return variance of motion."""
    buffer.append(center)
    if len(buffer) > maxlen:
        buffer.popleft()
    if len(buffer) < 5:
        return 0.0
    xs = np.array([c[0] for c in buffer], dtype=np.float32)
    ys = np.array([c[1] for c in buffer], dtype=np.float32)
    return float(np.var(xs) + np.var(ys))

def prep_flow_gray(bgr: np.ndarray) -> np.ndarray:
    """Convert ROI to fixed-size grayscale for flow comparisons."""
    if bgr is None or bgr.size == 0:
        return np.zeros(_FLOW_SIZE, np.uint8)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, _FLOW_SIZE, interpolation=cv2.INTER_LINEAR)

def flow_mag(curr_gray: np.ndarray, prev_gray: np.ndarray) -> float:
    """Dense optical-flow magnitude between two fixed-size gray crops."""
    if curr_gray.shape != prev_gray.shape or curr_gray.size == 0 or prev_gray.size == 0:
        return 0.0
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None,
        0.5, 3, 15, 3, 5, 1.2, 0
    )
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).mean()
    return float(mag)

def passed_passive_liveness(stats: Dict[str, Any], cfg: Dict[str, Any]) -> bool:
    """
    Combine sharpness + (motion OR flow) with thresholds from config.
    stats keys: median_sharpness, motion_var, flow_mag (optional)
    """
    if not cfg.get("liveness", {}).get("enabled", False):
        return True
    liv = cfg["liveness"]
    min_sharp = float(liv.get("min_sharpness", 80))
    min_motion = float(liv.get("min_motion_px_var", 5))
    min_flow = float(liv.get("min_flow_mag", 0.0))

    ok_sharp = float(stats.get("median_sharpness", 0.0)) >= min_sharp
    ok_motion = float(stats.get("motion_var", 0.0)) >= min_motion
    ok_flow = True if min_flow <= 0 else (float(stats.get("flow_mag", 0.0)) >= min_flow)

    return bool(ok_sharp and (ok_motion or ok_flow))

# ---------------- Blink detection (MediaPipe EAR or edge-variance fallback) ----------------

_MP_READY = False
_MP_FACEMESH = None

def _ensure_facemesh():
    global _MP_READY, _MP_FACEMESH
    if _MP_READY:
        return _MP_FACEMESH
    try:
        import mediapipe as mp  # type: ignore
        _MP_FACEMESH = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            refine_landmarks=True,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        _MP_READY = True
    except Exception:
        _MP_FACEMESH = None
        _MP_READY = True
    return _MP_FACEMESH

def _pad_clip_bbox(bbox, W, H, pad_ratio=0.25):
    x1, y1, x2, y2 = map(int, bbox)
    w = max(1, x2 - x1); h = max(1, y2 - y1)
    dx = int(w * pad_ratio); dy = int(h * pad_ratio)
    x1 = max(0, x1 - dx); y1 = max(0, y1 - dy)
    x2 = min(W, x2 + dx); y2 = min(H, y2 + dy)
    return x1, y1, x2, y2

def _dist(a, b):
    return float(np.linalg.norm(np.array(a, dtype=np.float32) - np.array(b, dtype=np.float32)))

# MediaPipe landmark indices for eyes
_L_EYE = [33, 160, 158, 133, 153, 144]
_R_EYE = [263, 387, 385, 362, 380, 373]

def _ear_from_mesh(landmarks, w, h):
    def pt(i):
        lm = landmarks[i]
        return np.array([lm.x * w, lm.y * h], dtype=np.float32)
    def ear(ids):
        p1, p2, p3, p4, p5, p6 = [pt(i) for i in ids]
        return ( _dist(p2, p6) + _dist(p3, p5) ) / (2.0 * _dist(p1, p4) + 1e-6)
    le = ear(_L_EYE); re = ear(_R_EYE)
    return (le + re) * 0.5

def _eye_closed_mediapipe(frame_bgr, bbox, ear_thresh):
    fm = _ensure_facemesh()
    if fm is None:
        return None
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = _pad_clip_bbox(bbox, W, H, pad_ratio=0.25)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    res = fm.process(roi_rgb)
    if not getattr(res, "multi_face_landmarks", None):
        return None
    lms = res.multi_face_landmarks[0].landmark
    ear = _ear_from_mesh(lms, roi.shape[1], roi.shape[0])
    closed = bool(ear < ear_thresh)
    return (closed, ear)   # simpler return

def _eye_closed_edgevar(frame_bgr, face_obj, bbox, var_ratio_thresh: float):
    """
    Fallback using InsightFace 5-point kps + Laplacian variance near eyes.
    If eye patch variance << ROI sharpness, treat as 'closed'.
    Returns: ((closed: bool, signal: float), "ev")
    signal = eye_var / roi_sharp (smaller -> more likely closed)
    """
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = _pad_clip_bbox(bbox, W, H, pad_ratio=0.25)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return (False, 0.0), "ev"
    roi_sharp = sharpness_laplacian(roi)

    if not hasattr(face_obj, "kps") or face_obj.kps is None:
        return (False, 0.0), "ev"
    kps = np.array(face_obj.kps)  # [5,2] -> left_eye, right_eye, nose, mouth_l, mouth_r

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    fx1, fy1, fx2, fy2 = map(int, bbox)
    face_w = max(1, fx2 - fx1); face_h = max(1, fy2 - fy1)
    patch_w = max(12, int(0.10 * face_w))
    patch_h = max(8,  int(0.06 * face_h))

    def patch_var(cx, cy):
        cx, cy = int(cx), int(cy)
        px1 = max(0, cx - patch_w // 2); px2 = min(W, cx + patch_w // 2)
        py1 = max(0, cy - patch_h // 2); py2 = min(H, cy + patch_h // 2)
        crop = gray[py1:py2, px1:px2]
        if crop.size == 0:
            return 0.0
        return float(cv2.Laplacian(crop, cv2.CV_32F).var())

    lv = patch_var(kps[0, 0], kps[0, 1])
    rv = patch_var(kps[1, 0], kps[1, 1])
    eye_var = (lv + rv) * 0.5

    closed = (eye_var < (var_ratio_thresh * max(1.0, roi_sharp)))
    signal = eye_var / (max(1.0, roi_sharp))
    return (closed, signal), "ev"

class BlinkTracker:
    """
    Tracks blinks per detection 'tag' and judges 'blink_ok' within a rolling window.
    - Prefers MediaPipe EAR if available/allowed; otherwise uses edge-variance fallback.
    """
    def __init__(self, ear_thresh=0.21, ear_frames=2, window_s=8.0, min_blinks=1,
                 use_mediapipe: str = "auto", patch_var_ratio=0.18):
        self.ear_thresh = float(ear_thresh)
        self.ear_frames = int(ear_frames)
        self.window_s = float(window_s)
        self.min_blinks = int(min_blinks)
        self.use_mediapipe = str(use_mediapipe).lower()  # "auto" | "on" | "off"
        self.patch_var_ratio = float(patch_var_ratio)
        self.state: Dict[str, Dict[str, Any]] = {}  # tag -> {"closed_consec": int, "blinks": deque[timestamps]}

    def _want_mp(self) -> bool:
        if self.use_mediapipe == "off":
            return False
        if self.use_mediapipe == "on":
            return _ensure_facemesh() is not None
        # "auto": prefer if available
        return _ensure_facemesh() is not None

    def step(self, tag: str, frame_bgr, face_obj, bbox, tnow=None):
        """
        Returns: (blink_ok, blinks_in_window, closed_now, method, signal)
          - method: "mp" (EAR) or "ev" (edge variance) or "none"
          - signal: EAR if mp, else eye_var/roi_sharp ratio (lower => more closed)
        """
        if tnow is None:
            tnow = time.time()
        S = self.state.setdefault(tag, {"closed_consec": 0, "blinks": deque()})

        closed_now, method, signal = False, "none", 0.0

        if self._want_mp():
            mp_res = _eye_closed_mediapipe(frame_bgr, bbox, self.ear_thresh)
            if mp_res is not None:
                closed_now, signal = mp_res
                method = "mp"
            else:
                (closed_now, signal), method = _eye_closed_edgevar(
                    frame_bgr, face_obj, bbox, self.patch_var_ratio
                )
        else:
            # fallback if mediapipe is off or unavailable
            (closed_now, signal), method = _eye_closed_edgevar(
                frame_bgr, face_obj, bbox, self.patch_var_ratio
            )

        # ---- simple FSM for blink counting ----
        if closed_now:
            S["closed_consec"] += 1
        else:
            if S["closed_consec"] >= self.ear_frames:
                S["blinks"].append(tnow)
            S["closed_consec"] = 0

        # prune old blinks
        while S["blinks"] and (tnow - S["blinks"][0]) > self.window_s:
            S["blinks"].popleft()

        blink_ok = (len(S["blinks"]) >= self.min_blinks)
        return blink_ok, len(S["blinks"]), closed_now, method, float(signal)
