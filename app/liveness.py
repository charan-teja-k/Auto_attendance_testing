# ========================= app/liveness.py =========================
# Robust, multi-metric liveness for CPU:
#   * BlinkTracker: EAR (MediaPipe) or Edge-Variance fallback, with motion/photometric guards
#   * LiveMetrics: texture/sharpness, moiré, depth via flow nonplanarity, rPPG SNR,
#                  plus screen-flicker and bezel-edge detectors for replay attacks
#
# No heavy models required. Works with InsightFace + optional MediaPipe.

from __future__ import annotations
from typing import Deque, Tuple, Dict, Any
from collections import deque
import time
import math

import cv2
import numpy as np

# -------------------- common utils --------------------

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

# -------------------- MediaPipe EAR path (optional) --------------------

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
    if ear < ear_close: return "closed", float(ear)
    if ear > ear_open:  return "open", float(ear)
    return "mid", float(ear)

# -------------------- Edge-variance fallback --------------------

def _eye_state_edgevar(frame_bgr, face_obj, bbox,
                       var_close_ratio: float, var_open_ratio: float,
                       min_face_sharp: float):
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = _pad_clip_bbox(bbox, W, H, pad_ratio=0.20)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return "mid", 0.0

    gray_full = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    face_var = _lap_var(gray_full)
    if face_var < min_face_sharp:
        return "mid", 0.0

    if not hasattr(face_obj, "kps") or face_obj.kps is None:
        return "mid", 0.0

    # InsightFace kps: [left_eye, right_eye, nose, mouth_l, mouth_r]
    kps = np.array(face_obj.kps, dtype=np.float32)
    kps[:, 0] -= x1; kps[:, 1] -= y1

    h, w = gray_full.shape[:2]
    patch_w = max(12, int(0.10 * (x2 - x1)))
    patch_h = max( 8, int(0.06 * (y2 - y1)))

    def patch_var(cx, cy):
        cx, cy = int(cx), int(cy)
        px1 = max(0, cx - patch_w // 2); px2 = min(w, cx + patch_w // 2)
        py1 = max(0, cy - patch_h // 2); py2 = min(h, cy + patch_h // 2)
        crop = gray_full[py1:py2, px1:px2]
        if crop.size == 0: return 0.0
        return _lap_var(crop)

    lv = patch_var(kps[0, 0], kps[0, 1])
    rv = patch_var(kps[1, 0], kps[1, 1])
    eye_var = (lv + rv) * 0.5
    r = eye_var / (face_var + 1e-6)

    if r < var_close_ratio: return "closed", float(r)
    if r > var_open_ratio:  return "open", float(r)
    return "mid", float(r)

# -------------------- Blink Tracker --------------------

class BlinkTracker:
    def __init__(self,
                 ear_thresh=0.18, ear_frames=3, window_s=8.0, min_blinks=2,
                 use_mediapipe: str = "auto",
                 patch_var_ratio=0.12, ear_open_margin=0.05, var_open_margin=0.06,
                 min_face_sharp=50.0,
                 motion_guard: bool = True, max_global_flow: float = 2.0,
                 max_dir_coherence_rad: float = 0.60, lockout_after_shake_s: float = 1.0,
                 photometric_guard: bool = True, max_brightness_jump: float = 0.14):
        self.ear_close = float(ear_thresh)
        self.ear_open  = float(ear_thresh + abs(ear_open_margin))
        self.var_close = float(patch_var_ratio)
        self.var_open  = float(patch_var_ratio + abs(var_open_margin))
        self.ear_frames = int(ear_frames)
        self.window_s = float(window_s)
        self.min_blinks = int(min_blinks)
        self.use_mediapipe = str(use_mediapipe).lower()
        self.min_face_sharp = float(min_face_sharp)
        # guards
        self.motion_guard = bool(motion_guard)
        self.max_global_flow = float(max_global_flow)
        self.max_dir_coherence_rad = float(max_dir_coherence_rad)
        self.lockout_after_shake_s = float(lockout_after_shake_s)
        self.photometric_guard = bool(photometric_guard)
        self.max_brightness_jump = float(max_brightness_jump)
        self.state: Dict[str, Dict[str, Any]] = {}

    def _want_mp(self) -> bool:
        if self.use_mediapipe == "off": return False
        if self.use_mediapipe == "on":  return _ensure_facemesh() is not None
        return _ensure_facemesh() is not None

    @staticmethod
    def _roi_gray(frame_bgr, bbox, pad_ratio=0.15):
        H, W = frame_bgr.shape[:2]
        x1, y1, x2, y2 = _pad_clip_bbox(bbox, W, H, pad_ratio=pad_ratio)
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0: return None, (x1, y1, x2, y2)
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

    def _flow_stats(self, prev_gray, gray):
        if prev_gray is None or gray is None: return None, None
        # resize to same size for LK
        if prev_gray.shape != gray.shape:
            gray = cv2.resize(gray, (prev_gray.shape[1], prev_gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        prev_gray = np.ascontiguousarray(prev_gray)
        gray      = np.ascontiguousarray(gray)
        p0 = self._grid_points(prev_gray.shape, nx=6, ny=4)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None,
                                             winSize=(15,15), maxLevel=2,
                                             criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        if p1 is None or st is None: return None, None
        good = st.flatten() == 1
        if not np.any(good): return None, None
        flow = p1[good] - p0[good]
        mags = np.sqrt((flow**2).sum(axis=1))
        med_mag = float(np.median(mags))
        ang = np.arctan2(flow[:,1], flow[:,0])
        mean_ang = float(np.angle(np.mean(np.exp(1j*ang))))
        ang_diff = np.angle(np.exp(1j*(ang - mean_ang)))
        dir_std = float(np.std(ang_diff))
        return med_mag, dir_std

    def _guard_check(self, S, gray_now, tnow) -> Tuple[bool, str]:
        if S.get("shake_until", 0.0) > tnow:
            return True, S.get("lock_reason", "guard")
        reason = None
        if self.photometric_guard and S.get("prev_gray") is not None and gray_now is not None:
            g0 = S["prev_gray"]
            if g0.shape == gray_now.shape:
                mad = float(np.mean(cv2.absdiff(g0, gray_now))) / 255.0
                if mad > self.max_brightness_jump:
                    S["shake_until"] = tnow + self.lockout_after_shake_s
                    S["lock_reason"] = "bright"; reason = "bright"
        if self.motion_guard and S.get("prev_gray") is not None and gray_now is not None:
            mag, dir_std = self._flow_stats(S["prev_gray"], gray_now)
            if mag is not None and mag > self.max_global_flow and (dir_std is None or dir_std < self.max_dir_coherence_rad):
                S["shake_until"] = tnow + self.lockout_after_shake_s
                S["lock_reason"] = "shake"; reason = "shake"
        if reason: return True, reason
        return False, ""

    def step(self, tag: str, frame_bgr, face_obj, bbox, tnow=None):
        if tnow is None: tnow = time.time()
        S = self.state.setdefault(tag, {
            "closed_consec": 0, "blinks": deque(), "phase": "open",
            "prev_gray": None, "shake_until": 0.0, "lock_reason": ""
        })
        gray_now, _ = self._roi_gray(frame_bgr, bbox, pad_ratio=0.15)

        # measure eye state
        method, signal = "none", 0.0
        state = None
        if self._want_mp():
            state, signal = _eye_state_mediapipe(frame_bgr, bbox, self.ear_close, self.ear_open)
            method = "mp" if state is not None else "ev"
            if state is None:
                state, signal = _eye_state_edgevar(frame_bgr, face_obj, bbox, self.var_close, self.var_open, self.min_face_sharp)
        else:
            state, signal = _eye_state_edgevar(frame_bgr, face_obj, bbox, self.var_close, self.var_open, self.min_face_sharp)
            method = "ev"

        if state is None:
            if gray_now is not None: S["prev_gray"] = gray_now
            return (len(S["blinks"]) >= self.min_blinks, len(S["blinks"]), False, "none", 0.0)

        if state == "mid": state = S["phase"]

        # guards
        guard_active, reason = self._guard_check(S, gray_now, tnow)
        if guard_active:
            S["closed_consec"] = 0; S["phase"] = "open"
            tag_suffix = "*g[" + reason + "]"
            method = (method + tag_suffix) if method in ("mp", "ev") else method
            if gray_now is not None: S["prev_gray"] = gray_now
            while S["blinks"] and (tnow - S["blinks"][0]) > self.window_s:
                S["blinks"].popleft()
            return (len(S["blinks"]) >= self.min_blinks, len(S["blinks"]), state == "closed", method, float(signal))

        # FSM
        closed_now = (state == "closed")
        if closed_now:
            S["closed_consec"] += 1; S["phase"] = "closed"
        else:
            if S["phase"] == "closed" and S["closed_consec"] >= self.ear_frames:
                S["blinks"].append(tnow)
            S["closed_consec"] = 0; S["phase"] = "open"

        while S["blinks"] and (tnow - S["blinks"][0]) > self.window_s:
            S["blinks"].popleft()
        if gray_now is not None: S["prev_gray"] = gray_now

        blink_ok = (len(S["blinks"]) >= self.min_blinks)
        return blink_ok, len(S["blinks"]), closed_now, method, float(signal)

# -------------------- Multi-metric passive liveness --------------------

class LiveMetrics:
    """
    Computes per-frame cues and a rolling composite score:
      - texture_sharpness: normalized Laplacian var (0..1)
      - moire_peak: spectral ring peakiness (0..1, higher = more moiré → more likely spoof)
      - flow_nonplanarity: 3D-ish micro-motions (0..1, higher = more likely live)
      - rppg_snr: pulse SNR in [0.8, 2.5] Hz (0..1)
      - screen_flicker: narrow-band temporal flicker typical of displays (0..1)
      - bezel: strong long straight edges near ROI borders (0..1)
    Final score = w1*texture + w2*(1-moire) + w3*nonplanarity + w4*rppg
    (screen/bezel are used as hard negatives, not added to score)
    """
    def __init__(self,
                 win_seconds: float = 8.0, fps_hint: float = 30.0,
                 weights=(0.20, 0.20, 0.35, 0.25),   # texture, (1-moire), depth, rppg
                 min_face_sharp: float = 45.0,
                 flow_grid=(6,4), flow_margin=0.08,
                 rppg_band=(0.8, 2.5),   # ~48–150 BPM
                 rppg_min_len_s: float = 7.0,
                 rppg_min_snr: float = 0.18):
        self.win_seconds = float(win_seconds)
        self.fps_hint = float(fps_hint)
        self.weights = weights
        self.min_face_sharp = float(min_face_sharp)
        self.gx, self.gy = flow_grid
        self.flow_margin = float(flow_margin)
        self.rppg_lo, self.rppg_hi = rppg_band
        self.rppg_min_len_s = float(rppg_min_len_s)
        self.rppg_min_snr = float(rppg_min_snr)
        # per-tag buffers
        self.state: Dict[str, Dict[str, Any]] = {}

    # ---------- helpers ----------
    @staticmethod
    def _roi(frame_bgr, bbox, pad_ratio=0.20):
        H, W = frame_bgr.shape[:2]
        x1, y1, x2, y2 = _pad_clip_bbox(bbox, W, H, pad_ratio=pad_ratio)
        roi = frame_bgr[y1:y2, x1:x2]
        return roi

    @staticmethod
    def _normalize01(x, lo, hi):
        if hi <= lo: return 0.0
        v = (x - lo) / (hi - lo)
        return float(np.clip(v, 0.0, 1.0))

    def _texture_and_moire(self, roi_bgr):
        if roi_bgr is None or roi_bgr.size == 0:
            return 0.0, 0.0
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

        # texture / sharpness (normalize LapVar by log scale)
        lv = _lap_var(gray)
        # empirical normalization: logsquash between [30, 400]
        texture = self._normalize01(math.log(lv + 1e-6), math.log(30.0), math.log(400.0))

        # moiré: strong narrow-band ring in FFT magnitude → higher peakiness
        g = cv2.resize(gray, (128, 128))
        G = np.fft.fftshift(np.fft.fft2(g))
        mag = np.abs(G)
        mag = np.log1p(mag)
        h, w = mag.shape
        cy, cx = h//2, w//2
        rr = np.hypot(*np.ogrid[-cy:h-cy, -cx:w-cx])
        r = rr.astype(np.int32)
        rmax = min(cx, cy) - 1
        bins = [np.mean(mag[r==k]) for k in range(1, rmax)]
        if len(bins) < 10:
            moire_peak = 0.0
        else:
            arr = np.array(bins, dtype=np.float32)
            lo_i, hi_i = int(0.08*len(arr)), int(0.85*len(arr))
            band = arr[lo_i:hi_i]
            if band.size == 0:
                moire_peak = 0.0
            else:
                med = float(np.median(band)) + 1e-6
                moire_peak = float((float(np.max(band)) - med) / med)
                moire_peak = np.clip(moire_peak, 0.0, 2.0) / 2.0  # 0..1
        return texture, moire_peak

    def _grid_points(self, shape):
        h, w = shape[:2]
        xs = np.linspace(self.flow_margin*w, (1.0-self.flow_margin)*w, self.gx, dtype=np.float32)
        ys = np.linspace(self.flow_margin*h, (1.0-self.flow_margin)*h, self.gy, dtype=np.float32)
        xv, yv = np.meshgrid(xs, ys)
        return np.stack([xv.ravel(), yv.ravel()], axis=1)

    def _flow_nonplanarity(self, prev_gray, gray):
        # Returns depth_score in [0..1]; higher => more likely live (micro-parallax)
        if prev_gray is None or gray is None:
            return 0.0
        if prev_gray.shape != gray.shape:
            gray = cv2.resize(gray, (prev_gray.shape[1], prev_gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        prev_gray = np.ascontiguousarray(prev_gray)
        gray      = np.ascontiguousarray(gray)
        p0 = self._grid_points(prev_gray.shape)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None,
                                             winSize=(15,15), maxLevel=2,
                                             criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        if p1 is None or st is None:
            return 0.0
        g = st.flatten() == 1
        if not np.any(g):
            return 0.0
        f = p1[g] - p0[g]
        if f.shape[0] < 6:
            return 0.0
        # fit an affine flow model; residuals measure nonplanarity
        A = np.hstack([p0[g], np.ones((f.shape[0],1))])  # [x y 1]
        Mx, *_ = np.linalg.lstsq(A, f[:,0], rcond=None)
        My, *_ = np.linalg.lstsq(A, f[:,1], rcond=None)
        f_pred = np.stack([A@Mx, A@My], axis=1)
        res = np.linalg.norm(f - f_pred, axis=1)
        mags = np.linalg.norm(f, axis=1) + 1e-6
        rel = np.median(res / mags)
        # map typical ranges: photo ~0.02-0.08, live ~0.10-0.30
        depth_score = self._normalize01(rel, 0.05, 0.22)
        return depth_score

    # ---- replay-specific detectors ----
    def _screen_flicker(self, S, roi_bgr, tnow):
        """Detect narrow-band temporal flicker typical of displays.
           Returns score in [0..1] (higher => more screen-like) and peak Hz."""
        if roi_bgr is None or roi_bgr.size == 0:
            return 0.0, 0.0
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        lum = float(np.mean(gray))
        S.setdefault("flicker", deque())
        S["flicker"].append((tnow, lum))
        # keep window
        while len(S["flicker"]) >= 2 and (tnow - S["flicker"][0][0]) > self.win_seconds:
            S["flicker"].popleft()
        if len(S["flicker"]) < 60:   # need some time
            return 0.0, 0.0

        ts = np.array([t for t,_ in S["flicker"]], dtype=np.float64)
        xs = np.array([v for _,v in S["flicker"]], dtype=np.float64)
        # detrend
        xblur = cv2.GaussianBlur(xs.reshape(-1,1), (0,0), sigmaX=2.0).reshape(-1)
        xs = xs - xblur
        xs = xs - float(np.mean(xs))

        dts = np.diff(ts)
        if dts.size == 0: return 0.0, 0.0
        dt = float(np.median(dts))
        if dt <= 0: return 0.0, 0.0
        N = xs.size
        if N < 64: return 0.0, 0.0

        wv = np.hanning(N)
        X = np.abs(np.fft.rfft(xs * wv))**2
        freqs = np.fft.rfftfreq(N, d=dt)
        M = min(X.size, freqs.size)
        X, freqs = X[:M], freqs[:M]

        # Look for narrowband peak OUTSIDE the rPPG band
        mask_band = (freqs >= max(3.0, self.rppg_hi + 0.5)) & (freqs <= (0.5/dt - 1e-3))
        if not np.any(mask_band):
            return 0.0, 0.0
        band = X[mask_band]
        if band.size == 0: return 0.0, 0.0

        peak = float(np.max(band))
        med  = float(np.median(band)) + 1e-9
        peakiness = (peak - med) / med  # narrow-band prominence
        peakiness = float(np.clip(peakiness, 0.0, 4.0)) / 4.0
        peak_hz = float(freqs[mask_band][np.argmax(band)])
        return peakiness, peak_hz

    def _border_edges(self, roi_bgr):
        """Detect strong long straight edges along the ROI border (phone bezel).
           Returns score [0..1]."""
        if roi_bgr is None or roi_bgr.size == 0:
            return 0.0
        h, w = roi_bgr.shape[:2]
        g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (5,5), 0)
        edges = cv2.Canny(g, 50, 150)
        # focus on thin band near borders
        band = np.zeros_like(edges)
        bw = max(3, int(0.05*w))
        bh = max(3, int(0.05*h))
        band[:bh,:] = edges[:bh,:]
        band[-bh:,:] = edges[-bh:,:]
        band[:,:bw] |= edges[:,:bw]
        band[:,-bw:] |= edges[:,-bw:]
        lines = cv2.HoughLinesP(band, 1, np.pi/180, threshold=60,
                                minLineLength=int(0.6*min(h,w)), maxLineGap=10)
        if lines is None:
            return 0.0
        total_len = sum(np.hypot(l[0][2]-l[0][0], l[0][3]-l[0][1]) for l in lines)
        norm = (2*(h+w)) + 1e-6
        score = float(np.clip(total_len / norm, 0.0, 2.0)) / 2.0
        return score

    # ---------- main ----------
    def step(self, tag: str, frame_bgr, face_obj, bbox, tnow=None):
        if tnow is None: tnow = time.time()
        S = self.state.setdefault(tag, {
            "prev_gray": None, "ppg": deque(), "last_ts": None
        })

        roi = self._roi(frame_bgr, bbox, pad_ratio=0.20)
        if roi is None or roi.size == 0:
            return {"score": 0.0, "texture": 0.0, "moire": 0.0,
                    "depth": 0.0, "rppg": 0.0, "rppg_ok": False, "bpm": 0.0,
                    "screen": 0.0, "screen_hz": 0.0, "bezel": 0.0}

        # 1) image-level
        texture, moire_peak = self._texture_and_moire(roi)

        # 2) depth / nonplanarity from flow residuals
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        depth_score = 0.0
        if S["prev_gray"] is not None:
            depth_score = self._flow_nonplanarity(S["prev_gray"], gray)
        S["prev_gray"] = gray

        # 3) temporal rPPG
        rppg_snr, rppg_ok, bpm = self._rppg_update(S, roi, tnow)

        # 4) replay detectors
        scr_score, scr_hz = self._screen_flicker(S, roi, tnow)
        bezel = self._border_edges(roi)

        # combine: penalize moire by using (1 - moire)
        w1, w2, w3, w4 = self.weights
        composite = (w1*texture) + (w2*(1.0 - moire_peak)) + (w3*depth_score) + (w4*rppg_snr)

        return {"score": float(np.clip(composite, 0.0, 1.0)),
                "texture": texture, "moire": moire_peak,
                "depth": depth_score, "rppg": rppg_snr,
                "rppg_ok": bool(rppg_ok), "bpm": bpm,
                "screen": scr_score, "screen_hz": scr_hz, "bezel": bezel}

    # (robust rPPG implementation)
    def _rppg_update(self, S, roi_bgr, tnow):
        if roi_bgr is None or roi_bgr.size == 0: return 0.0, False, 0.0
        h, w = roi_bgr.shape[:2]
        y1 = int(0.45*h); y2 = int(0.85*h)
        x1 = int(0.10*w); x2 = int(0.45*w)
        x3 = int(0.55*w); x4 = int(0.90*w)
        L = roi_bgr[y1:y2, x1:x2]; R = roi_bgr[y1:y2, x3:x4]
        if L.size == 0 or R.size == 0: return 0.0, False, 0.0
        g = 0.5*(float(np.mean(L[:,:,1])) + float(np.mean(R[:,:,1])))
        S["ppg"].append((tnow, g))
        while len(S["ppg"]) >= 2 and (tnow - S["ppg"][0][0]) > self.win_seconds:
            S["ppg"].popleft()

        if not S["ppg"] or (S["ppg"][-1][0] - S["ppg"][0][0]) < self.rppg_min_len_s:
            return 0.0, False, 0.0

        ts = np.array([t for t, _ in S["ppg"]], dtype=np.float64)
        xs = np.array([v for _, v in S["ppg"]], dtype=np.float64)
        xblur = cv2.GaussianBlur(xs.reshape(-1, 1), (0, 0), sigmaX=2.0).reshape(-1)
        xs = xs - xblur
        dts = np.diff(ts)
        if dts.size == 0:
            return 0.0, False, 0.0
        dt = float(np.median(dts))
        if dt <= 0:
            return 0.0, False, 0.0
        xs = xs - float(np.mean(xs))
        N = int(xs.size)
        if N < 64:
            return 0.0, False, 0.0
        wv = np.hanning(N)
        X = np.abs(np.fft.rfft(xs * wv))**2
        freqs = np.fft.rfftfreq(N, d=dt)
        M = int(min(X.size, freqs.size))
        if M <= 1: return 0.0, False, 0.0
        X = X[:M]; freqs = freqs[:M]

        band_mask  = (freqs >= self.rppg_lo) & (freqs <= self.rppg_hi)
        noise_mask = (freqs >= 0.2) & (freqs < self.rppg_lo)
        if not np.any(band_mask) or not np.any(noise_mask):
            return 0.0, False, 0.0

        band = X[band_mask]
        noise_region = X[noise_mask]
        if noise_region.size == 0:
            return 0.0, False, 0.0

        peak = float(np.max(band))
        noise = float(np.mean(noise_region)) + 1e-9
        snr = peak / noise
        snr_norm = self._normalize01(math.log(snr + 1e-9), math.log(1.2), math.log(6.0))
        ok = (snr_norm >= self.rppg_min_snr)

        peak_idx = int(np.argmax(band))
        band_freqs = freqs[band_mask]
        hr_hz = float(band_freqs[peak_idx])
        bpm = 60.0 * hr_hz

        return snr_norm, ok, bpm

# ======================= /app/liveness.py =======================
