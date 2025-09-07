# =============================
# app/utils.py (updated)
# =============================
from __future__ import annotations
import json, os
from pathlib import Path
from typing import List, Tuple, Dict, Any
import numpy as np

# ---------- tiny helpers ----------
def _expand(p: str | Path) -> Path:
    """Expand ~ and environment vars, return Path (not resolved yet)."""
    return Path(os.path.expandvars(os.path.expanduser(str(p))))

def _anchor(base: Path, p: str | Path) -> Path:
    """Anchor relative path under base (config dir)."""
    p = _expand(p)
    return p if p.is_absolute() else (base / p)

def _mkparent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


# ---------- Config I/O ----------
def load_config(path: str = "config.yaml") -> dict:
    """
    Load YAML config and anchor any relative entries under the directory
    containing the config file itself. This lets you keep ONE config file
    and still be safe regardless of current working directory (CWD).
    """
    import yaml

    cfg_path = _expand(path).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base = cfg_path.parent  # anchor root

    # Normalize/anchor path-like values under cfg['paths']
    paths = cfg.get("paths", {})
    if isinstance(paths, dict):
        norm_paths: Dict[str, str] = {}
        for k, v in paths.items():
            if v is None or v == "":
                continue
            pv = _anchor(base, v).resolve()
            norm_paths[k] = str(pv)
        cfg["paths"] = norm_paths

    # Optional: normalize numeric tuples in detection.det_size
    det = cfg.get("detection", {})
    if isinstance(det, dict) and "det_size" in det and det["det_size"] is not None:
        ds = det["det_size"]
        if isinstance(ds, (list, tuple)) and len(ds) == 2:
            det["det_size"] = (int(ds[0]), int(ds[1]))
        cfg["detection"] = det

    return cfg


# ---------- Model init ----------
def init_model(model_name: str = "buffalo_l", ctx_id: int = 0, det_size: tuple[int, int] = (640, 640)):
    import insightface
    app = insightface.app.FaceAnalysis(name=model_name)
    app.prepare(ctx_id=ctx_id, det_size=det_size)
    return app


# ---------- Enrollment I/O ----------
def save_enrollment(embeddings: np.ndarray, meta: List[dict], emb_path: str | Path, idx_path: str | Path):
    emb_p = _expand(emb_path).resolve()
    idx_p = _expand(idx_path).resolve()
    _mkparent(emb_p)
    _mkparent(idx_p)
    np.save(str(emb_p), embeddings.astype('float32'))
    with open(idx_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_enrollment(emb_path: str | Path, idx_path: str | Path) -> Tuple[np.ndarray, List[dict]]:
    emb_p = _expand(emb_path).resolve()
    idx_p = _expand(idx_path).resolve()
    if not emb_p.exists() or not idx_p.exists():
        return np.zeros((0, 512), dtype=np.float32), []
    gallery = np.load(str(emb_p)).astype('float32')
    with open(idx_p, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # ensure L2-normalization
    if gallery.size:
        n = np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-9
        gallery = gallery / n
    return gallery, meta


# ---------- Detection + Embedding ----------
def detect_and_embed(app, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
    import cv2
    if image_bgr is None or image_bgr.size == 0:
        return []
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    faces = app.get(rgb)
    out: List[Dict[str, Any]] = []
    for f in faces:
        if not hasattr(f, "bbox") or not hasattr(f, "normed_embedding"):
            continue
        out.append({
            "bbox": [int(f.bbox[0]), int(f.bbox[1]), int(f.bbox[2]), int(f.bbox[3])],
            "embedding": np.asarray(f.normed_embedding, dtype=np.float32)
        })
    return out


# ---------- Similarity ----------
def cosine_sims(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return A @ b

def top_match(embeddings: np.ndarray, vec: np.ndarray, threshold: float = 0.65) -> Tuple[int, float]:
    v = vec / (np.linalg.norm(vec) + 1e-9) if vec.ndim == 1 else vec
    sims = cosine_sims(embeddings, v)
    i = int(np.argmax(sims))
    s = float(sims[i])
    return (i if s >= threshold else -1, s)


# ---------- BBox helpers ----------
def pad_bbox(b: Tuple[int, int, int, int], W: int, H: int, ratio: float) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = map(int, b)
    w, h = x2 - x1, y2 - y1
    p = int(max(w, h) * ratio)
    return max(0, x1 - p), max(0, y1 - p), min(W, x2 + p), min(H, y2 + p)


# ---------- Small-face rescue ----------
def rescue_small_face(
    frame_bgr,
    bbox,
    app,
    pad_ratio: float,
    scale_min: float,
    scale_max: float,
    target_face_px: int,
):
    """
    Try to salvage embeddings for small faces by zooming into a padded ROI,
    re-detecting at a higher scale, and extracting the embedding.
    Returns: (ok: bool, vec: np.ndarray|None, used_scale: float)
    """
    import cv2
    import numpy as np

    if frame_bgr is None or frame_bgr.size == 0:
        return False, None, 1.0

    H, W = frame_bgr.shape[:2]
    try:
        x1, y1, x2, y2 = pad_bbox(bbox, W, H, pad_ratio)
    except Exception:
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, x1); y1 = max(0, y1)
        x2 = min(W, x2); y2 = min(H, y2)

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return False, None, 1.0

    bx1, by1, bx2, by2 = map(int, bbox)
    fw = max(1, bx2 - bx1)
    fh = max(1, by2 - by1)
    fmin = float(min(fw, fh))

    scale_needed = target_face_px / fmin if fmin > 0 else scale_max
    used_scale = float(max(scale_min, min(scale_max, scale_needed)))

    up = cv2.resize(roi, None, fx=used_scale, fy=used_scale, interpolation=cv2.INTER_LINEAR)
    rgb_up = cv2.cvtColor(up, cv2.COLOR_BGR2RGB)

    try:
        dets = app.get(rgb_up)
    except Exception:
        return False, None, used_scale

    dets = [] if dets is None else (list(dets) if not isinstance(dets, (list, tuple)) else dets)
    if not dets:
        return False, None, used_scale

    def _area(d):
        try:
            x1u, y1u, x2u, y2u = map(int, d.bbox)
            return max(0, x2u - x1u) * max(0, y2u - y1u)
        except Exception:
            return -1

    f_best = max(dets, key=_area)
    if not hasattr(f_best, "normed_embedding"):
        return False, None, used_scale

    vec = np.asarray(f_best.normed_embedding, dtype=np.float32)
    if vec.size == 0:
        return False, None, used_scale

    vec = vec / (float(np.linalg.norm(vec)) + 1e-9)
    return True, vec, used_scale


# ---------- Model init convenience from config ----------
def init_model_from_cfg(cfg: Dict[str, Any]):
    det_cfg = cfg.get("detection", {})
    det_size = tuple(det_cfg.get("det_size", (640, 640)))
    return init_model(cfg["model"]["name"], cfg["model"]["ctx_id"], det_size=det_size)
