# import numpy as np
# try:
#     import faiss
# except Exception:  # pragma: no cover
#     faiss = None

# def build_faiss(embeddings: np.ndarray, nlist: int = 64):
#     if faiss is None:
#         raise RuntimeError("faiss not installed")
#     d = embeddings.shape[1]
#     quantizer = faiss.IndexFlatIP(d)  # cosine on normalized vectors == inner product
#     index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
#     index.train(embeddings)
#     index.add(embeddings)
#     return index

# def search_faiss(index, vec: np.ndarray, k: int = 1):
#     import numpy as np
#     D, I = index.search(vec.reshape(1, -1).astype('float32'), k)
#     return int(I[0][0]), float(D[0][0])

from __future__ import annotations
import numpy as np
try:
import faiss # type: ignore
except Exception: # pragma: no cover
faiss = None




def build_faiss(embeddings: np.ndarray, nlist: int = 64):
"""Build an IVF-Flat IP index over L2-normalized embeddings (cosine ~ IP)."""
if faiss is None:
raise RuntimeError("faiss not installed")
if embeddings is None or embeddings.size == 0:
raise ValueError("empty embeddings")
d = int(embeddings.shape[1])
quantizer = faiss.IndexFlatIP(d)
index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
index.train(embeddings.astype('float32'))
index.add(embeddings.astype('float32'))
return index




def search_faiss(index, vec: np.ndarray, k: int = 1):
"""Return (index, score) of best match using FAISS IP search."""
if vec.ndim == 1:
q = vec.reshape(1, -1).astype('float32')
else:
q = vec.astype('float32')
D, I = index.search(q, k)
return int(I[0][0]), float(D[0][0])