# ========================= app/liveness.py =========================
# Robust blink anti-spoofing:
# - Primary: MediaPipe FaceMesh EAR with hysteresis (close < ear_close, open > ear_open) + N consecutive frames
# - Fallback: Edge-variance ratio with hysteresis + min-sharpness guard + N consecutive frames
# - Blink counted only on OPEN -> CLOSED(>=N frames) -> OPEN transition
# - NEW: Motion guard (optical-flow) + Photometric guard (ROI brightness jump) to defeat shaking photos/phones.

from __future__ import annotations
from typing import Deque, Tuple, Dict, Any
from collections import deque
import time

import cv2
import numpy as np

# -------------------- Small helpers --------------------

def _pad_clip_bbox(bbox, W, H, pad_ratio=0.25):
    x1, y1, x2, y2 = map(int, bbox)
    w = max(1, x2 - x1); h = max(1, y2 - y1)
    dx = int(w * pad_ratio); dy = int(h * pad_ratio)
    x1 = max(0, x1 - dx); y1 = max(0, y1 - dy)
    x2 = min(W, x2 + dx); y2 = min(H, y2 + dy)
    return x1, y1, x2, y2

def _lap_var(gray: np.ndarray) -> float:
    if gray is None or gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())

def _dist(a, b):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    return float(np.linalg.norm(a - b))

# -------------------- MediaPipe EAR path --------------------

_MP_READY = False
_MP_FACEMESH = None

def _ensure_facemesh():
    """Lazy-init MediaPipe FaceMesh. Returns FaceMesh or None."""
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

# MediaPipe eye landmark indices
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

def _eye_state_mediapipe(frame_bgr, bbox, ear_close, ear_open):
    """
    Returns ("closed"/"open"/"mid", signal=EAR) or (None, 0.0) if no face landmarks.
    """
    fm = _ensure_facemesh()
    if fm is None:
        return None, 0.0
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = _pad_clip_bbox(bbox, W, H, pad_ratio=0.25)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None, 0.0
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    res = fm.process(roi_rgb)
    if not getattr(res, "multi_face_landmarks", None):
        return None, 0.0
    lms = res.multi_face_landmarks[0].landmark
    ear = _ear_from_mesh(lms, roi.shape[1], roi.shape[0])
    if ear < ear_close:
        return "closed", float(ear)
    if ear > ear_open:
        return "open", float(ear)
    return "mid", float(ear)

# -------------------- Edge-variance fallback --------------------

def _eye_state_edgevar(frame_bgr, face_obj, bbox,
                       var_close_ratio: float, var_open_ratio: float,
                       min_face_sharp: float):
    """
    Uses InsightFace 5-point kps. Compute eye texture variance vs whole-face sharpness.
      r = eye_var / face_var
    CLOSED when r < var_close_ratio; OPEN when r > var_open_ratio; MID otherwise.
    Returns: ("closed"/"open"/"mid", r) or ("mid", 0.0) on failure.
    """
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = _pad_clip_bbox(bbox, W, H, pad_ratio=0.20)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return "mid", 0.0

    gray_full = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    face_var = _lap_var(gray_full)
    if face_var < min_face_sharp:
        # too blurry/dim to trust edge-variance; avoid false "closed"
        return "mid", 0.0

    if not hasattr(face_obj, "kps") or face_obj.kps is None:
        return "mid", 0.0

    # InsightFace kps: [left_eye, right_eye, nose, mouth_l, mouth_r]
    kps = np.array(face_obj.kps, dtype=np.float32)
    kps[:, 0] -= x1
    kps[:, 1] -= y1

    h, w = gray_full.shape[:2]
    patch_w = max(12, int(0.10 * (x2 - x1)))
    patch_h = max( 8, int(0.06 * (y2 - y1)))

    def patch_var(cx, cy):
        cx, cy = int(cx), int(cy)
        px1 = max(0, cx - patch_w // 2); px2 = min(w, cx + patch_w // 2)
        py1 = max(0, cy - patch_h // 2); py2 = min(h, cy + patch_h // 2)
        crop = gray_full[py1:py2, px1:px2]
        if crop.size == 0:
            return 0.0
        return _lap_var(crop)

    lv = patch_var(kps[0, 0], kps[0, 1])
    rv = patch_var(kps[1, 0], kps[1, 1])
    eye_var = (lv + rv) * 0.5
    r = eye_var / (face_var + 1e-6)

    if r < var_close_ratio:
        return "closed", float(r)
    if r > var_open_ratio:
        return "open", float(r)
    return "mid", float(r)

# -------------------- Blink Tracker --------------------

class BlinkTracker:
    """
    Debounced blink counter with hysteresis + anti-spoof guards.
    - Count a blink only on OPEN -> CLOSED(>=ear_frames) -> OPEN transition.
    - Prefer MediaPipe EAR; otherwise edge-variance fallback with hysteresis and sharpness guard.
    - NEW: motion/photometric guards prevent closures during camera shake or uniform brightness jumps.
    """
    def __init__(self,
                 ear_thresh=0.18,            # close threshold for EAR
                 ear_frames=3,               # consecutive closed frames to accept a closure
                 window_s=8.0,
                 min_blinks=2,
                 use_mediapipe: str = "auto",# "auto" | "on" | "off"
                 patch_var_ratio=0.12,       # close ratio for fallback (r < this => closed)
                 ear_open_margin=0.05,       # EAR open = ear_thresh + margin
                 var_open_margin=0.06,       # ratio open = patch_var_ratio + margin
                 min_face_sharp=50.0,        # fallback guard (ignore decisions when face too blurry)
                 # ---- NEW spoof guards (all optional) ----
                 motion_guard: bool = True,
                 max_global_flow: float = 2.8,      # px/frame; if median flow exceeds → guard
                 lockout_after_shake_s: float = 0.60, # suspend counting for this many seconds
                 photometric_guard: bool = True,
                 max_brightness_jump: float = 0.14   # mean abs diff / 255 across ROI
                 ):
        # Hysteresis thresholds
        self.ear_close = float(ear_thresh)
        self.ear_open  = float(ear_thresh + abs(ear_open_margin))
        self.var_close = float(patch_var_ratio)
        self.var_open  = float(patch_var_ratio + abs(var_open_margin))

        self.ear_frames = int(ear_frames)
        self.window_s = float(window_s)
        self.min_blinks = int(min_blinks)
        self.use_mediapipe = str(use_mediapipe).lower()
        self.min_face_sharp = float(min_face_sharp)

        # Guards
        self.motion_guard = bool(motion_guard)
        self.max_global_flow = float(max_global_flow)
        self.lockout_after_shake_s = float(lockout_after_shake_s)
        self.photometric_guard = bool(photometric_guard)
        self.max_brightness_jump = float(max_brightness_jump)

        # tag -> state
        self.state: Dict[str, Dict[str, Any]] = {}  # per-tag

    def _want_mp(self) -> bool:
        if self.use_mediapipe == "off":
            return False
        if self.use_mediapipe == "on":
            return _ensure_facemesh() is not None
        # "auto": prefer if available
        return _ensure_facemesh() is not None

    # ---------- Guards helpers ----------
    @staticmethod
    def _roi_gray(frame_bgr, bbox, pad_ratio=0.15):
        H, W = frame_bgr.shape[:2]
        x1, y1, x2, y2 = _pad_clip_bbox(bbox, W, H, pad_ratio=pad_ratio)
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return None, (x1, y1, x2, y2)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        return gray, (x1, y1, x2, y2)

    @staticmethod
    def _grid_points(shape, nx=6, ny=4, margin=0.08):
        h, w = shape[:2]
        xs = np.linspace(margin*w, (1.0-margin)*w, nx, dtype=np.float32)
        ys = np.linspace(margin*h, (1.0-margin)*h, ny, dtype=np.float32)
        xv, yv = np.meshgrid(xs, ys)
        pts = np.stack([xv.ravel(), yv.ravel()], axis=1)
        return pts

    def _compute_flow(self, prev_gray, gray):
        if prev_gray is None or gray is None:
            return None
        # grid LK flow
        p0 = self._grid_points(prev_gray.shape, nx=6, ny=4)
        p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None,
                                               winSize=(15,15), maxLevel=2,
                                               criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        if p1 is None or st is None:
            return None
        good = st.flatten() == 1
        if not np.any(good):
            return None
        flow = p1[good] - p0[good]
        mags = np.sqrt((flow**2).sum(axis=1))
        med = float(np.median(mags))
        return med

    def _guard_check(self, S, gray_now, tnow) -> Tuple[bool, str]:
        """
        Returns (guard_active, reason_str). When guard is active, we should NOT
        accumulate closed_consec or count blinks.
        """
        # Quick lockout after a detected shake
        if S.get("shake_until", 0.0) > tnow:
            return True, "shake"

        reason = None
        # Photometric jump (uniform brightness change)
        if self.photometric_guard and S.get("prev_gray") is not None and gray_now is not None:
            g0 = S["prev_gray"]
            if g0.shape == gray_now.shape:
                mad = float(np.mean(cv2.absdiff(g0, gray_now))) / 255.0
                if mad > self.max_brightness_jump:
                    S["shake_until"] = tnow + self.lockout_after_shake_s
                    reason = "bright"
        # Motion magnitude
        if self.motion_guard and S.get("prev_gray") is not None and gray_now is not None:
            flow_med = self._compute_flow(S["prev_gray"], gray_now)
            if flow_med is not None and flow_med > self.max_global_flow:
                S["shake_until"] = tnow + self.lockout_after_shake_s
                reason = "shake"

        if reason:
            return True, reason
        return False, ""

    # ---------- Main step ----------
    def step(self, tag: str, frame_bgr, face_obj, bbox, tnow=None):
        """
        Returns: (blink_ok, blinks_in_window, closed_now, method, signal)
          - method: "mp" (EAR) or "ev" (edge variance) or "none" (+ optional "*g" if guard active)
          - signal: EAR if mp, else ratio r (eye_var/face_var)
        """
        if tnow is None:
            tnow = time.time()
        S = self.state.setdefault(tag, {
            "closed_consec": 0,
            "blinks": deque(),
            "phase": "open",
            # guards cache
            "prev_gray": None,
            "shake_until": 0.0
        })

        # Precompute ROI gray for guards
        gray_now, _ = self._roi_gray(frame_bgr, bbox, pad_ratio=0.15)

        # --- measure eye state
        method, signal = "none", 0.0
        state = None
        if self._want_mp():
            state, signal = _eye_state_mediapipe(frame_bgr, bbox, self.ear_close, self.ear_open)
            if state is not None:
                method = "mp"
            else:
                state, signal = _eye_state_edgevar(frame_bgr, face_obj, bbox, self.var_close, self.var_open, self.min_face_sharp)
                method = "ev"
        else:
            state, signal = _eye_state_edgevar(frame_bgr, face_obj, bbox, self.var_close, self.var_open, self.min_face_sharp)
            method = "ev"

        if state is None:
            # update prev_gray then bail
            if gray_now is not None:
                S["prev_gray"] = gray_now
            return (len(S["blinks"]) >= self.min_blinks, len(S["blinks"]), False, "none", 0.0)

        # Translate "mid" via hysteresis using last phase (prevents jitter)
        if state == "mid":
            state = S["phase"]

        # --- Guards
        guard_active, reason = self._guard_check(S, gray_now, tnow)
        if guard_active:
            # We still report the eye state for UI, but we DO NOT accumulate closed frames or count blinks.
            # Mark method to show guarded status in HUD: "mp*g" / "ev*g"
            method = (method + "*g") if method in ("mp", "ev") else method
            closed_now_visual = (state == "closed")
            # update prev_gray and prune window
            if gray_now is not None:
                S["prev_gray"] = gray_now
            while S["blinks"] and (tnow - S["blinks"][0]) > self.window_s:
                S["blinks"].popleft()
            return (len(S["blinks"]) >= self.min_blinks, len(S["blinks"]), closed_now_visual, method, float(signal))

        # --- FSM with consecutive closed frames requirement (only when not guarded)
        closed_now = (state == "closed")
        if closed_now:
            S["closed_consec"] += 1
            S["phase"] = "closed"
        else:
            # just opened
            if S["phase"] == "closed" and S["closed_consec"] >= self.ear_frames:
                S["blinks"].append(tnow)
            S["closed_consec"] = 0
            S["phase"] = "open"

        # prune old blinks
        while S["blinks"] and (tnow - S["blinks"][0]) > self.window_s:
            S["blinks"].popleft()

        # cache for next frame
        if gray_now is not None:
            S["prev_gray"] = gray_now

        blink_ok = (len(S["blinks"]) >= self.min_blinks)
        return blink_ok, len(S["blinks"]), closed_now, method, float(signal)
# ======================= /app/liveness.py =======================
