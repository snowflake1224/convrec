from __future__ import annotations

import hashlib
import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder:
    """Sentence encoder. Uses sentence-transformers (BGE-small by default); falls back to a hashed
    bag-of-words encoder if the model cannot be loaded (offline, no torch). The fallback is only
    meant to keep the code path runnable; quality is much lower and it is reported in `.kind`."""

    def __init__(self, model_name="BAAI/bge-small-en-v1.5", max_len=128, device=None, allow_fallback=True):
        self.model_name, self.kind, self.dim = model_name, "sbert", 384
        self._m = None
        if model_name in (None, "hashing"):   # explicit offline mode (used by tests)
            self.kind = "hashing"
            return
        try:
            from sentence_transformers import SentenceTransformer
            self._m = SentenceTransformer(model_name, device=device)
            self._m.max_seq_length = max_len
            self.dim = self._m.get_sentence_embedding_dimension()
        except Exception as e:  # noqa: BLE001
            if not allow_fallback:
                raise
            print(f"[encoder] could not load {model_name} ({type(e).__name__}); using hashing fallback")
            self.kind, self.dim = "hashing", 384

    def _hash(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in str(t).lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(n, 1e-8, None)

    def encode(self, texts, query=False, batch_size=64) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(t) if t is not None else "" for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._m is None:
            return self._hash(texts)
        if query and "bge" in self.model_name.lower():
            texts = [BGE_QUERY_PREFIX + t for t in texts]
        return np.asarray(self._m.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                         convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)
