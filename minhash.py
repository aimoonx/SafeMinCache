"""MinHash signatures and a banded LSH index.

k hash functions h_i(x) = (a_i * xxh32(x) + b_i) mod (2^31 - 1); the
signature of a set is the element-wise minimum over its members.
"""
import numpy as np
import xxhash

PRIME = np.uint64((1 << 31) - 1)


class MinHasher:
    def __init__(self, k: int = 128, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.k = k
        self.a = rng.integers(1, int(PRIME), k).astype(np.uint64)
        self.b = rng.integers(0, int(PRIME), k).astype(np.uint64)

    def signature(self, items) -> np.ndarray:
        h = np.array([xxhash.xxh32_intdigest(x.encode()) for x in items] or [0], dtype=np.uint64)
        return ((self.a[:, None] * h[None, :] + self.b[:, None]) % PRIME).min(axis=1)


def jaccard_estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Fraction of signature positions on which the two signatures agree."""
    return float((sig_a == sig_b).mean())


class LSHIndex:
    """Banding LSH: b bands of rho rows; a query probes one bucket per band."""

    def __init__(self, bands: int = 16, rows: int = 8):
        self.bands, self.rows = bands, rows
        self.tables = [dict() for _ in range(bands)]
        self.signatures = []

    def add(self, sig: np.ndarray) -> int:
        j = len(self.signatures)
        self.signatures.append(sig)
        for t in range(self.bands):
            key = sig[t * self.rows:(t + 1) * self.rows].tobytes()
            self.tables[t].setdefault(key, []).append(j)
        return j

    def query(self, sig: np.ndarray, max_candidates: int = 20) -> list:
        cand = set()
        for t in range(self.bands):
            cand.update(self.tables[t].get(sig[t * self.rows:(t + 1) * self.rows].tobytes(), []))
        cand = list(cand)
        if len(cand) > max_candidates:
            sims = (np.stack([self.signatures[j] for j in cand]) == sig).mean(1)
            cand = [cand[i] for i in np.argsort(-sims)[:max_candidates]]
        return cand
