# # ==== Live Attendance GUI (InsightFace + Liveness) ====
# # - Opens a window
# # - Draws bounding boxes, ID labels, and liveness status
# # - Shows zoomed face preview + FPS + Present count
# # - Press 'q' to quit

# import cv2, csv, time
# import numpy as np
# from pathlib import Path
# from datetime import datetime
# from collections import defaultdict, deque

# # --- project imports ---
# from app.utils import load_config, init_model, load_enrollment

# # ------------------- LOAD CONFIG & MODEL -------------------
# cfg = load_config("config.yaml")

# det_cfg = cfg.get("detection", {})
# UPSCALE = float(det_cfg.get("upscale", 1.75))  # 1.0 means off

# # Handle relative paths when running from notebooks/
# cwd = Path.cwd().resolve()
# repo_root = cwd.parent if cwd.name == "notebooks" else cwd

# # Model init
# app = init_model(cfg["model"]["name"], cfg["model"]["ctx_id"])

# # ------------------- CONFIG VALUES -------------------
# # session
# FRAME_SKIP = int(cfg.get("session", {}).get("frame_skip", 10))
# MIN_HITS   = int(cfg.get("session", {}).get("min_hits", 2))
# THRESH     = float(cfg.get("session", {}).get("similarity_threshold", 0.75))
# MARGIN     = float(cfg.get("session", {}).get("margin", 0.06))  # optional

# # camera
# DEVICE_INDEX = int(cfg.get("camera", {}).get("device_index", 0))
# CAM_W        = int(cfg.get("camera", {}).get("width", 1280))
# CAM_H        = int(cfg.get("camera", {}).get("height", 720))

# # liveness (from your config)
# liv = cfg.get("liveness", {})
# LIVENESS_ENABLED  = bool(liv.get("enabled", True))
# MIN_SHARPNESS     = float(liv.get("min_sharpness", 80.0))     # Laplacian variance
# MIN_MOTION_MAD    = float(liv.get("min_motion_px_var", 5.0))  # mean abs pixel diff
# MIN_FLOW_MAG      = float(liv.get("min_flow_mag", 0.6))       # default if absent
# MIN_TIME_BETWEEN  = float(liv.get("min_time_between_hits_s", 10.0))
# MIN_FACE_PX       = int(liv.get("min_face_px", 100))
# PAD_RATIO         = float(liv.get("pad_ratio", 0.35))

# # internal liveness params
# LIVENESS_WINDOW = 5
# FLOW_SIZE       = (128, 128)  # fixed size for flow (prevents broadcasting errors)

# # paths
# paths = cfg.get("paths", {})
# emb_path     = (repo_root / paths.get("embeddings", "runtime/embeddings.npy")).resolve()
# index_path   = (repo_root / paths.get("index", "runtime/index.json")).resolve()
# sessions_dir = (repo_root / paths.get("sessions_dir", "runtime/sessions")).resolve()
# sessions_dir.mkdir(parents=True, exist_ok=True)
# ts = datetime.now().strftime("%Y%m%d_%H%M%S")
# sess_dir = (sessions_dir / ts)
# sess_dir.mkdir(parents=True, exist_ok=True)
# csv_path = sess_dir / "session_attendance.csv"
# print("[info] session folder:", sess_dir)

# # ------------------- ENROLLMENT -------------------
# gallery, meta = load_enrollment(str(emb_path), str(index_path))  # gallery: (N, 512) L2-normed
# N = gallery.shape[0]
# if N == 0:
#     raise RuntimeError(f"No enrolled templates found at {emb_path}. Run 02_build_embeddings.ipynb first.")
# print(f"[info] Loaded gallery: {N} students")

# # ------------------- HELPERS -------------------
# COL_OK     = (60, 200, 60)    # green
# COL_WARN   = (0, 200, 255)    # amber
# COL_FAIL   = (0, 60, 255)     # red
# COL_BOX    = (0, 255, 255)    # yellow for neutral box
# FONT       = cv2.FONT_HERSHEY_SIMPLEX

# # ---- Camera helpers (Windows-friendly) ----
# def probe_cameras(max_idx=6):
#     """Return a list of indices that open successfully (best-effort)."""
#     found = []
#     for i in range(max_idx):
#         cap = None
#         for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
#             cap = cv2.VideoCapture(i, api)
#             if cap.isOpened():
#                 ok, _ = cap.read()
#                 if ok:
#                     found.append(i)
#                     break
#             if cap is not None:
#                 cap.release()
#     return sorted(set(found))

# def open_cam(idx, width=None, height=None):
#     """Open a camera index with robust backend fallbacks and set resolution."""
#     cap = None
#     for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
#         cap = cv2.VideoCapture(idx, api)
#         if cap.isOpened():
#             break
#         cap.release()
#         cap = None

#     if cap is None or not cap.isOpened():
#         return None

#     if width:  cap.set(cv2.CAP_PROP_FRAME_WIDTH,  int(width))
#     if height: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

#     actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     print(f"[info] Camera {idx} opened at {actual_w}x{actual_h}")
#     return cap

# def detect_upscaled(app, frame_bgr, scale=1.75):
#     """
#     Run the InsightFace detector/embedding on an upscaled copy of the frame,
#     then map each detection's bbox back down to the original frame coordinates.
#     Embeddings remain valid (they were computed on the upscaled face crop).
#     """
#     if abs(scale - 1.0) < 1e-3:
#         return app.get(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

#     H, W = frame_bgr.shape[:2]
#     up = cv2.resize(frame_bgr, (int(W*scale), int(H*scale)), interpolation=cv2.INTER_LINEAR)

#     dets_up = app.get(cv2.cvtColor(up, cv2.COLOR_BGR2RGB))

#     inv = 1.0 / scale
#     dets = []
#     for f in dets_up:
#         x1, y1, x2, y2 = map(int, f.bbox)
#         bx1 = int(x1 * inv); by1 = int(y1 * inv)
#         bx2 = int(x2 * inv); by2 = int(y2 * inv)
#         f.bbox = (bx1, by1, bx2, by2)  # mutate in-place for downstream compatibility
#         dets.append(f)
#     return dets

# def cosine_sims(A, b):
#     return A @ b  # A: (N,D), b: (D,)

# def pick_top2(sims):
#     i1 = int(np.argmax(sims)); s1 = float(sims[i1])
#     sims2 = sims.copy(); sims2[i1] = -1e9
#     i2 = int(np.argmax(sims2)); s2 = float(sims2[i2])
#     return (i1, s1, i2, s2)

# def _pad_bbox(bbox, W, H, ratio=PAD_RATIO):
#     x1,y1,x2,y2 = map(int, bbox)
#     w, h = x2 - x1, y2 - y1
#     pad = int(max(w, h) * ratio)
#     x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
#     x2 = min(W, x2 + pad); y2 = min(H, y2 + pad)
#     return (x1, y1, x2, y2)

# def sharpness_laplace(bgr):
#     if bgr is None or bgr.size == 0: return 0.0
#     g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
#     return float(cv2.Laplacian(g, cv2.CV_64F).var())

# def _prep_gray_fixed(bgr, size=FLOW_SIZE):
#     g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
#     return cv2.resize(g, size, interpolation=cv2.INTER_LINEAR)

# def motion_metrics(curr_gray, prev_gray):
#     mad = float(cv2.mean(cv2.absdiff(curr_gray, prev_gray))[0])
#     flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None,
#                                         0.5, 3, 15, 3, 5, 1.2, 0)
#     mag = float(np.sqrt(flow[...,0]**2 + flow[...,1]**2).mean())
#     return mad, mag

# # Liveness state
# recent_crops = defaultdict(lambda: deque(maxlen=LIVENESS_WINDOW))  # roll -> gray crops
# prev_gray    = {}      # roll -> previous FLOW_SIZE gray
# last_marked  = {}      # roll -> timestamp for cool-off

# def passes_liveness(roll, frame_bgr, bbox):
#     if not LIVENESS_ENABLED:
#         return True, "LIVE"
#     H, W = frame_bgr.shape[:2]

#     bx1,by1,bx2,by2 = map(int, bbox)
#     if (bx2 - bx1) < MIN_FACE_PX or (by2 - by1) < MIN_FACE_PX:
#         return False, "Too small"

#     x1,y1,x2,y2 = _pad_bbox(bbox, W, H, PAD_RATIO)
#     roi_bgr = frame_bgr[y1:y2, x1:x2]
#     if roi_bgr.size == 0:
#         return False, "Invalid crop"

#     if sharpness_laplace(roi_bgr) < MIN_SHARPNESS:
#         return False, "Blur"

#     curr = _prep_gray_fixed(roi_bgr, FLOW_SIZE)
#     mad, mag = 0.0, 0.0
#     if roll in prev_gray:
#         mad, mag = motion_metrics(curr, prev_gray[roll])
#     prev_gray[roll] = curr
#     recent_crops[roll].append(curr)

#     live = (mad >= MIN_MOTION_MAD) or (mag >= MIN_FLOW_MAG)
#     return live, f"MAD {mad:.1f} | FLOW {mag:.2f}"

# # EMA bbox smoothing for display (per detection index)
# bbox_prev = {}
# def smooth_bbox(tag, bbox, alpha=0.55):
#     if tag not in bbox_prev:
#         bbox_prev[tag] = bbox
#         return bbox
#     (x,y,x2,y2) = map(int, bbox)
#     (px,py,px2,py2) = map(int, bbox_prev[tag])
#     sx  = int(alpha*x  + (1-alpha)*px)
#     sy  = int(alpha*y  + (1-alpha)*py)
#     sx2 = int(alpha*x2 + (1-alpha)*px2)
#     sy2 = int(alpha*y2 + (1-alpha)*py2)
#     bbox_prev[tag] = (sx,sy,sx2,sy2)
#     return bbox_prev[tag]

# def draw_label(img, text, org, color=COL_OK, scale=0.6, thickness=2):
#     cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)

# def draw_box_with_label(img, bbox, label, color):
#     x1,y1,x2,y2 = map(int, bbox)
#     cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
#     # label background
#     (tw, th), bl = cv2.getTextSize(label, FONT, 0.6, 2)
#     cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
#     cv2.putText(img, label, (x1 + 3, y1 - 6), FONT, 0.6, (0,0,0), 2, cv2.LINE_AA)

# # Attendance state
# hit_counts     = defaultdict(int)  # roll -> consecutive hits
# first_seen     = {}                # roll -> HH:MM:SS
# marked_present = set()

# # ------------------- CAMERA LOOP (GUI) -------------------
# print(f"[info] Trying camera index {DEVICE_INDEX} ...")
# cap = open_cam(DEVICE_INDEX, CAM_W, CAM_H)

# if cap is None:
#     print("[warn] Primary index failed. Probing other indices...")
#     candidates = probe_cameras(max_idx=6)
#     print("[info] Usable camera indices found:", candidates)
#     if candidates:
#         cap = open_cam(candidates[0], CAM_W, CAM_H)

# if cap is None:
#     raise RuntimeError(
#         f"Cannot open camera (requested index={DEVICE_INDEX}). "
#         "Close other apps (Zoom/Teams/Camera/OBS), enable Windows camera permissions, "
#         "or set a working index in config.yaml under camera.device_index."
#     )

# win_name = "Attendance – Live (q to quit)"
# cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

# frame_id = 0
# fps_t0 = time.time()
# fps_counter = 0
# fps_display = 0.0

# print("[info] Running GUI...")
# try:
#     while True:
#         ok, frame = cap.read()
#         if not ok:
#             print("[warn] Frame grab failed; stopping.")
#             break
#         frame_id += 1
#         fps_counter += 1
#         now = time.time()
#         if now - fps_t0 >= 1.0:
#             fps_display = fps_counter / (now - fps_t0)
#             fps_counter = 0
#             fps_t0 = now

#         # Inference every FRAME_SKIP frames; draw last boxes continuously
#         if frame_id % FRAME_SKIP == 0:
#             dets = detect_upscaled(app, frame, UPSCALE)
#         else:
#             dets = []

#         H, W = frame.shape[:2]
#         zoom_panel = None  # will draw on top-right

#         for idx, f in enumerate(dets):
#             if not hasattr(f, "bbox"):
#                 continue
#             bbox_raw = tuple(map(int, f.bbox))
#             bbox = smooth_bbox(f"det_{idx}", bbox_raw)

#             # Skip tiny detections early
#             if (bbox[2]-bbox[0]) < MIN_FACE_PX or (bbox[3]-bbox[1]) < MIN_FACE_PX:
#                 draw_box_with_label(frame, bbox, "Too small", COL_WARN)
#                 continue

#             # Recognition
#             vec  = np.asarray(f.normed_embedding, dtype=np.float32)
#             sims = cosine_sims(gallery, vec)
#             i1, s1, i2, s2 = pick_top2(sims)

#             # “Unknown” if below threshold or margin
#             if not (s1 >= THRESH and (s1 - s2) >= MARGIN):
#                 draw_box_with_label(frame, bbox, "Unknown", COL_FAIL)
#                 continue

#             roll = meta[i1]["roll"]; name = meta[i1]["name"]

#             # Liveness
#             live, ltxt = passes_liveness(roll, frame, bbox)

#             label = f"{roll} | {name}  sim:{s1:.2f}"
#             color = COL_OK if live else COL_FAIL
#             draw_box_with_label(frame, bbox, label, color)
#             # draw liveness line below box
#             draw_label(frame, f"Liveness: {('LIVE' if live else 'FAIL')} [{ltxt}]",
#                        (bbox[0], min(H-10, bbox[3] + 20)),
#                        color if live else COL_FAIL, scale=0.55, thickness=1)

#             # Zoom preview (first valid detection)
#             if zoom_panel is None:
#                 x1,y1,x2,y2 = _pad_bbox(bbox, W, H, PAD_RATIO)
#                 crop = frame[y1:y2, x1:x2]
#                 if crop.size:
#                     zoom_panel = cv2.resize(crop, (220, 220), interpolation=cv2.INTER_LINEAR)

#             # Attendance marking after liveness
#             if live:
#                 tnow = time.time()
#                 if roll in last_marked and (tnow - last_marked[roll]) < MIN_TIME_BETWEEN:
#                     hit_counts[roll] = min(hit_counts[roll] + 1, MIN_HITS)
#                 else:
#                     hit_counts[roll] += 1
#                 if roll not in first_seen:
#                     first_seen[roll] = datetime.now().strftime("%H:%M:%S")
#                 if (hit_counts[roll] >= MIN_HITS) and (roll not in marked_present):
#                     marked_present.add(roll)
#                     last_marked[roll] = time.time()
#                     print(f"[PRESENT] {roll} - {name} (sim={s1:.3f}, hits={hit_counts[roll]})")

#         # HUD overlays
#         draw_label(frame, f"FPS: {fps_display:.1f}", (10, 22), COL_OK)
#         draw_label(frame, f"Present: {len(marked_present)} / {N}", (10, 46), COL_OK)
#         draw_label(frame, "Press 'q' to quit", (10, 70), COL_WARN)

#         if zoom_panel is not None:
#             zh, zw = zoom_panel.shape[:2]
#             y0 = 10
#             x0 = W - zw - 10
#             frame[y0:y0+zh, x0:x0+zw] = zoom_panel
#             draw_label(frame, "Zoom", (x0, y0 + zh + 20), COL_BOX, scale=0.5)

#         cv2.imshow(win_name, frame)
#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):
#             break

# except KeyboardInterrupt:
#     print("\n[info] Stopped by user.")
# finally:
#     cap.release()
#     cv2.destroyAllWindows()

# # ------------------- SAVE CSV -------------------
# # de-duplicate students by roll from meta order
# seen = set()
# all_students = []
# for m in meta:
#     r = m["roll"]
#     if r not in seen:
#         seen.add(r)
#         all_students.append(m)

# with open(csv_path, "w", newline="", encoding="utf-8") as f:
#     w = csv.writer(f)
#     w.writerow(["Roll No", "Name", "First Seen", "Attendance"])
#     for m in all_students:
#         r, n = m["roll"], m["name"]
#         status = "Present" if r in marked_present else "Absent"
#         w.writerow([r, n, first_seen.get(r, ""), status])

# print(f"[done] Session saved: {csv_path}")
# print("[done] Present:", sorted(list(marked_present)))


# ==== Live Attendance GUI (InsightFace + Liveness + Small-Face Rescue) ====
# - Window UI with boxes, labels, liveness status, FPS, Present count
# - Zoom preview panel for the active face
# - Distance-friendly: detector det_size (via config) + global upscale + per-face rescue
# - Saves CSV per session under runtime/sessions/

from __future__ import annotations
import cv2, csv, time
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict, deque

# --- project imports ---
from app.utils import (
    load_config,
    init_model_from_cfg,
    load_enrollment,
    pad_bbox,
    rescue_small_face,
)
from app import liveness as livmod

# ------------------- LOAD CONFIG & MODEL -------------------
cfg = load_config("config.yaml")
# --- Sanity prints: confirm CUDA + det_size/upscale are set ---
import onnxruntime as ort, insightface
det_cfg = cfg.get("detection", {})
print("[debug] onnxruntime providers:", ort.get_available_providers())
print("[debug] insightface version:", insightface.__version__)
print("[debug] cfg.detection.det_size:", tuple(det_cfg.get("det_size", (640, 640))))
print("[debug] cfg.detection.upscale:", det_cfg.get("upscale", 1.0))
print("[debug] cfg.model.ctx_id:", cfg.get("model", {}).get("ctx_id", -1))


# detection/global upscale
DET = cfg.get("detection", {})
UPSCALE = float(DET.get("upscale", 1.75))  # 1.0 disables

# Handle relative paths when running from notebooks/
cwd = Path.cwd().resolve()
repo_root = cwd.parent if cwd.name == "notebooks" else cwd

# Model init (respects detection.det_size from config)
app = init_model_from_cfg(cfg)
# --- Sanity prints: what did the detector actually take as input size? ---
try:
    det_model = None
    # Try common keys InsightFace uses internally
    if hasattr(app, "models") and isinstance(app.models, dict):
        det_model = app.models.get("detection") or app.models.get("detector")
    # Try to read an input size/shape from the detector object
    det_size_runtime = None
    for attr in ("input_size", "input_shape", "det_size"):
        if det_model is not None and hasattr(det_model, attr):
            det_size_runtime = getattr(det_model, attr)
            break
    print("[debug] detector runtime size:", det_size_runtime)
except Exception as e:
    print("[debug] detector runtime size: <unavailable>", repr(e))


# ------------------- CONFIG VALUES -------------------
# session
SESS = cfg.get("session", {})
FRAME_SKIP = int(SESS.get("frame_skip", 10))
MIN_HITS   = int(SESS.get("min_hits", 2))
THRESH     = float(SESS.get("similarity_threshold", 0.74))
MARGIN     = float(SESS.get("margin", 0.06))  # optional but recommended

# camera
CAM = cfg.get("camera", {})
DEVICE_INDEX = int(CAM.get("device_index", 0))
CAM_W        = int(CAM.get("width", 1280))
CAM_H        = int(CAM.get("height", 720))

# liveness (from config)
LIV = cfg.get("liveness", {})
LIVENESS_ENABLED  = bool(LIV.get("enabled", True))
MIN_SHARPNESS     = float(LIV.get("min_sharpness", 70.0))
MIN_MOTION_MAD    = float(LIV.get("min_motion_px_var", 4.0))
MIN_FLOW_MAG      = float(LIV.get("min_flow_mag", 0.5))
MIN_TIME_BETWEEN  = float(LIV.get("min_time_between_hits_s", 10.0))
MIN_FACE_PX       = int(LIV.get("min_face_px", 80))
PAD_RATIO         = float(LIV.get("pad_ratio", 0.45))

# small-face rescue (from config)
RES = cfg.get("small_face_rescue", {})
RESCUE_ON   = bool(RES.get("enabled", True))
RES_MIN_PX  = int(RES.get("min_face_px", 48))
RES_PAD     = float(RES.get("pad_ratio", 0.70))
RES_SCALE   = float(RES.get("upscale_factor", 2.0))  # floor
RES_MAX     = float(RES.get("max_factor", 3.0))      # ✅ new param
RES_TARGET  = int(RES.get("target_face_px", 130))

# internal liveness params
LIVENESS_WINDOW = 5
FLOW_SIZE       = (128, 128)  # fixed size for flow

# paths
paths = cfg.get("paths", {})
emb_path     = (repo_root / paths.get("embeddings", "runtime/embeddings.npy")).resolve()
index_path   = (repo_root / paths.get("index", "runtime/index.json")).resolve()
sessions_dir = (repo_root / paths.get("sessions_dir", "runtime/sessions")).resolve()
sessions_dir.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
sess_dir = (sessions_dir / ts)
sess_dir.mkdir(parents=True, exist_ok=True)
csv_path = sess_dir / "session_attendance.csv"
print("[info] session folder:", sess_dir)

# ------------------- ENROLLMENT -------------------
gallery, meta = load_enrollment(str(emb_path), str(index_path))  # gallery: (N, 512) L2-normed
N = gallery.shape[0]
if N == 0:
    raise RuntimeError(f"No enrolled templates found at {emb_path}. Build embeddings first.")
print(f"[info] Loaded gallery: {N} students")

# ------------------- HELPERS -------------------
COL_OK     = (60, 200, 60)    # green
COL_WARN   = (0, 200, 255)    # amber
COL_FAIL   = (0, 60, 255)     # red
COL_BOX    = (0, 255, 255)    # yellow
FONT       = cv2.FONT_HERSHEY_SIMPLEX

# ---- Camera helpers (Windows-friendly) ----
def probe_cameras(max_idx=6):
    """Return a list of indices that open successfully (best-effort)."""
    found = []
    for i in range(max_idx):
        cap = None
        for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(i, api)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    found.append(i)
                    break
            if cap is not None:
                cap.release()
    return sorted(set(found))


def open_cam(idx, width=None, height=None):
    """Open a camera index with backend fallbacks and set resolution."""
    cap = None
    for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(idx, api)
        if cap.isOpened():
            break
        cap.release(); cap = None

    if cap is None or not cap.isOpened():
        return None

    if width:  cap.set(cv2.CAP_PROP_FRAME_WIDTH,  int(width))
    if height: cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[info] Camera {idx} opened at {actual_w}x{actual_h}")
    return cap


def detect_upscaled(app, frame_bgr, scale=1.75):
    """Run detector on an upscaled copy, map bboxes back to original coords."""
    if abs(scale - 1.0) < 1e-3:
        return app.get(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    H, W = frame_bgr.shape[:2]
    up = cv2.resize(frame_bgr, (int(W*scale), int(H*scale)), interpolation=cv2.INTER_LINEAR)
    dets_up = app.get(cv2.cvtColor(up, cv2.COLOR_BGR2RGB))

    inv = 1.0 / scale
    dets = []
    for f in dets_up:
        x1, y1, x2, y2 = map(int, f.bbox)
        bx1 = int(x1 * inv); by1 = int(y1 * inv)
        bx2 = int(x2 * inv); by2 = int(y2 * inv)
        f.bbox = (bx1, by1, bx2, by2)
        dets.append(f)
    return dets


def cosine_sims(A, b):
    return A @ b  # A: (N,D), b: (D,)


def pick_top2(sims):
    i1 = int(np.argmax(sims)); s1 = float(sims[i1])
    sims2 = sims.copy(); sims2[i1] = -1e9
    i2 = int(np.argmax(sims2)); s2 = float(sims2[i2])
    return (i1, s1, i2, s2)


def draw_label(img, text, org, color=COL_OK, scale=0.6, thickness=2):
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def draw_box_with_label(img, bbox, label, color):
    x1,y1,x2,y2 = map(int, bbox)
    cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
    (tw, th), bl = cv2.getTextSize(label, FONT, 0.6, 2)
    y_text = y1 - 6 if y1 - 6 > th + 6 else y1 + th + 6
    cv2.rectangle(img, (x1, y_text - th - 6), (x1 + tw + 6, y_text + 2), color, -1)
    cv2.putText(img, label, (x1 + 3, y_text), FONT, 0.6, (0,0,0), 2, cv2.LINE_AA)


# Attendance state
hit_counts     = defaultdict(int)  # roll -> consecutive hits
first_seen     = {}                # roll -> HH:MM:SS
marked_present = set()

# Liveness state (per detection index)
motion_buffers = defaultdict(lambda: deque(maxlen=30))  # tag -> deque[(x,y)]
prev_flow_gray = {}

# EMA bbox smoothing for display
bbox_prev = {}

def smooth_bbox(tag, bbox, alpha=0.55):
    if tag not in bbox_prev:
        bbox_prev[tag] = bbox
        return bbox
    (x,y,x2,y2) = map(int, bbox)
    (px,py,px2,py2) = map(int, bbox_prev[tag])
    sx  = int(alpha*x  + (1-alpha)*px)
    sy  = int(alpha*y  + (1-alpha)*py)
    sx2 = int(alpha*x2 + (1-alpha)*px2)
    sy2 = int(alpha*y2 + (1-alpha)*py2)
    bbox_prev[tag] = (sx,sy,sx2,sy2)
    return bbox_prev[tag]


# ------------------- CAMERA LOOP (GUI) -------------------
print(f"[info] Trying camera index {DEVICE_INDEX} ...")
cap = open_cam(DEVICE_INDEX, CAM_W, CAM_H)

if cap is None:
    print("[warn] Primary index failed. Probing other indices...")
    candidates = probe_cameras(max_idx=6)
    print("[info] Usable camera indices found:", candidates)
    if candidates:
        cap = open_cam(candidates[0], CAM_W, CAM_H)

if cap is None:
    raise RuntimeError(
        f"Cannot open camera (requested index={DEVICE_INDEX}). "
        "Close other apps (Zoom/Teams/Camera/OBS), enable OS camera permissions, "
        "or set a working index in config.yaml under camera.device_index."
    )

win_name = "Attendance – Live (q to quit)"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

frame_id = 0
fps_t0 = time.time()
fps_counter = 0
fps_display = 0.0

print("[info] Running GUI...")
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[warn] Frame grab failed; stopping.")
            break
        frame_id += 1
        fps_counter += 1
        now = time.time()
        if now - fps_t0 >= 1.0:
            fps_display = fps_counter / (now - fps_t0)
            fps_counter = 0
            fps_t0 = now

        # Global upscale (optional)
        if UPSCALE and UPSCALE != 1.0:
            frame = cv2.resize(frame, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_LINEAR)

        # Inference every FRAME_SKIP frames; draw last boxes continuously
        if frame_id % FRAME_SKIP == 0:
            dets = detect_upscaled(app, frame, UPSCALE)
        else:
            dets = []

        H, W = frame.shape[:2]
        zoom_panel = None  # will draw on top-right

        for idx, f in enumerate(dets):
            if not hasattr(f, "bbox"):
                continue
            bbox_raw = tuple(map(int, f.bbox))
            bbox = smooth_bbox(f"det_{idx}", bbox_raw)

            x1,y1,x2,y2 = bbox
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue

            # ---------- Small-face rescue path ----------
            small = (w < MIN_FACE_PX or h < MIN_FACE_PX)
            vec = None
            if small and RESCUE_ON and (w >= RES_MIN_PX and h >= RES_MIN_PX):
                ok_res, vec2 = rescue_small_face(frame, bbox, app, RES_PAD, RES_SCALE)
                if ok_res:
                    vec = vec2
                else:
                    draw_box_with_label(frame, bbox, f"Too small ({w}x{h})", COL_WARN)
                    continue
            elif small:
                draw_box_with_label(frame, bbox, f"Too small ({w}x{h})", COL_WARN)
                continue
            else:
                vec = np.asarray(f.normed_embedding, dtype=np.float32)

            # ---------- Recognition ----------
            v = vec / (np.linalg.norm(vec) + 1e-9)
            sims = gallery @ v
            i1 = int(np.argmax(sims)); s1 = float(sims[i1])
            sims2 = sims.copy(); sims2[i1] = -1e9
            i2 = int(np.argmax(sims2)); s2 = float(sims2[i2])

            if not (s1 >= THRESH and (s1 - s2) >= MARGIN):
                draw_box_with_label(frame, bbox, "Unknown", COL_FAIL)
                continue

            roll = meta[i1]["roll"]; name = meta[i1]["name"]

            # ---------- Liveness ----------
            px1,py1,px2,py2 = pad_bbox(bbox, W, H, PAD_RATIO)
            roi = frame[py1:py2, px1:px2]
            if roi.size == 0:
                continue
            sharp = livmod.sharpness_laplacian(roi)
            center = (x1 + w//2, y1 + h//2)
            motion_var = livmod.update_motion(motion_buffers[f"det_{idx}"], center)

            flow_val = 0.0
            g = livmod.prep_flow_gray(roi)
            if f"det_{idx}" in prev_flow_gray:
                flow_val = livmod.flow_mag(g, prev_flow_gray[f"det_{idx}"])
            prev_flow_gray[f"det_{idx}"] = g

            stats = {
                "median_sharpness": sharp,
                "motion_var": motion_var,
                "flow_mag": flow_val,
            }
            live_ok = livmod.passed_passive_liveness(stats, cfg)

            label = f"{roll} | {name}  sim:{s1:.2f}"
            color = COL_OK if live_ok else COL_FAIL
            draw_box_with_label(frame, bbox, label, color)
            draw_label(frame, f"Liveness: {'LIVE' if live_ok else 'FAIL'} | sharp {sharp:.0f} | flow {flow_val:.2f}",
                       (x1, min(H-10, y2 + 20)), color if live_ok else COL_FAIL, scale=0.5, thickness=1)

            # Zoom preview (first valid detection)
            if zoom_panel is None:
                zx1,zy1,zx2,zy2 = pad_bbox(bbox, W, H, PAD_RATIO)
                crop = frame[zy1:zy2, zx1:zx2]
                if crop.size:
                    zoom_panel = cv2.resize(crop, (220, 220), interpolation=cv2.INTER_LINEAR)

            # Attendance marking after liveness
            if live_ok:
                tnow = time.time()
                if roll in marked_present:
                    pass  # already marked; skip cool-off logic
                else:
                    hit_counts[roll] += 1
                    if roll not in first_seen:
                        first_seen[roll] = datetime.now().strftime("%H:%M:%S")
                    if hit_counts[roll] >= MIN_HITS:
                        marked_present.add(roll)
                        print(f"[PRESENT] {roll} - {name} (sim={s1:.3f}, hits={hit_counts[roll]})")

        # HUD overlays
        draw_label(frame, f"FPS: {fps_display:.1f}", (10, 24), COL_OK)
        draw_label(frame, f"Present: {len(marked_present)} / {N}", (10, 48), COL_OK)
        draw_label(frame, "Press 'q' to quit", (10, 72), COL_WARN)

        if zoom_panel is not None:
            zh, zw = zoom_panel.shape[:2]
            y0 = 10
            x0 = W - zw - 10
            frame[y0:y0+zh, x0:x0+zw] = zoom_panel
            draw_label(frame, "Zoom", (x0, y0 + zh + 18), COL_BOX, scale=0.5)

        cv2.imshow(win_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

except KeyboardInterrupt:
    print("\n[info] Stopped by user.")
finally:
    cap.release()
    cv2.destroyAllWindows()

# ------------------- SAVE CSV -------------------
# de-duplicate students by roll
seen = set(); all_students = []
for m in meta:
    r = m["roll"]
    if r not in seen:
        seen.add(r)
        all_students.append(m)

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["Roll No", "Name", "First Seen", "Attendance"])
    for m in all_students:
        r, n = m["roll"], m["name"]
        status = "Present" if r in marked_present else "Absent"
        w.writerow([r, n, first_seen.get(r, ""), status])

print(f"[done] Session saved: {csv_path}")
print("[done] Present:", sorted(list(marked_present)))

