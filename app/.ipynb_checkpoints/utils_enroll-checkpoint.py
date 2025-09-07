# app/utils_enroll.py
from pathlib import Path
import cv2, numpy as np
from app.utils import load_config, init_model, detect_and_embed, load_enrollment, save_enrollment

MIN_FACE_PX   = 70.0
MIN_SHARPNESS = 40.0

def _sharp(img_bgr, bbox):
    x1,y1,x2,y2 = map(int, bbox)
    x1,y1 = max(0,x1), max(0,y1); x2,y2 = min(img_bgr.shape[1],x2), min(img_bgr.shape[0],y2)
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0: return 0.0
    return float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

def add_or_update_student(folder_name: str, replace_if_exists: bool = True):
    cfg = load_config("config.yaml")
    root = Path.cwd().resolve()
    enr  = (root / cfg["paths"]["enrolled_dir"]).resolve()
    embp = str((root / cfg["paths"]["embeddings"]).resolve())
    idxp = str((root / cfg["paths"]["index"]).resolve())

    person_dir = Path(folder_name)
    if not person_dir.is_absolute():
        person_dir = enr / folder_name
    person_dir = person_dir.resolve()
    if not person_dir.exists():
        raise FileNotFoundError(f"Folder not found: {person_dir}")

    parts = person_dir.name.split('_', 1)
    roll  = parts[0]
    name  = parts[1] if len(parts) > 1 else parts[0]

    app = init_model(cfg["model"]["name"], cfg["model"]["ctx_id"])

    vecs = []
    for p in sorted(person_dir.glob("*.*")):
        if p.suffix.lower() not in {".jpg",".jpeg",".png",".bmp"}: continue
        img = cv2.imread(str(p))
        if img is None: continue
        dets = detect_and_embed(app, img)
        if not dets: continue
        f = max(dets, key=lambda d: (d["bbox"][2]-d["bbox"][0])*(d["bbox"][3]-d["bbox"][1]))
        x1,y1,x2,y2 = f["bbox"]
        if (x2-x1) < MIN_FACE_PX or (y2-y1) < MIN_FACE_PX: continue
        if _sharp(img, f["bbox"]) < MIN_SHARPNESS: continue
        v = f["embedding"].astype("float32"); v /= (np.linalg.norm(v)+1e-9)
        vecs.append(v)

    if not vecs:
        raise RuntimeError(f"No acceptable images in {person_dir.name}. Take closer/clearer photos or relax gates.")

    V = np.vstack(vecs).astype("float32"); V /= (np.linalg.norm(V, axis=1, keepdims=True)+1e-9)
    mean = V.mean(axis=0); mean /= (np.linalg.norm(mean)+1e-9)

    gallery, meta = load_enrollment(embp, idxp)
    idx = next((i for i,m in enumerate(meta) if str(m.get("roll","")) == str(roll)), -1)

    if idx >= 0 and replace_if_exists:
        print(f"[update] {roll} ({meta[idx].get('name')})")
        gallery[idx,:] = mean
        meta[idx]["name"] = name
    elif idx >= 0:
        print(f"[skip] {roll} exists; set replace_if_exists=True to overwrite.")
        return
    else:
        print(f"[append] {roll} - {name}")
        gallery = np.vstack([gallery, mean]) if gallery.size else mean.reshape(1,-1)
        meta.append({"roll": roll, "name": name})

    save_enrollment(gallery.astype("float32"), meta, embp, idxp)
    print(f"[done] Total students: {gallery.shape[0]}")
