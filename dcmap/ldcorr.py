"""Gene-gene correlation of MAGMA gene statistics by chromosome: whitening and null sampling.

  whitening   R + ridge*I with ridge = |min(smallest eigenvalue, 0)| + delta
  sampling    eigenvalues clipped at 0, unit variance restored
"""
import numpy as np

from .common import die


class LDBlocks:
    def __init__(self, F, cors, keep, keep_R=False):
        """F, cors: output of magma_io.parse_genes_raw; keep: indices (file order) of the analysis genes."""
        keep = np.unique(np.asarray(keep, int))
        if len(keep) < 3:
            die("fewer than 3 analysis genes")
        self.order = keep
        chrs = F.CHR.to_numpy()
        self.blocks = []
        self.wmin = np.inf
        pos = 0
        self._rep = []
        for c in dict.fromkeys(chrs):
            idx = np.where(chrs == c)[0]
            lo = idx[0]
            if not np.array_equal(idx, np.arange(lo, lo + len(idx))):
                die("chromosome %s is not contiguous in the .genes.raw" % c)
            sel = keep[(keep >= lo) & (keep < lo + len(idx))]
            if not len(sel):
                continue
            R = np.eye(len(idx))
            for k, i in enumerate(idx):
                r = cors[i]
                if len(r):
                    j0 = k - len(r)
                    R[k, j0:k] = r
                    R[j0:k, k] = r
            Rs = R[np.ix_(sel - lo, sel - lo)]
            w, V = np.linalg.eigh(Rs)
            self.wmin = min(self.wmin, float(w.min()))
            self.blocks.append((slice(pos, pos + len(sel)), V, w))
            self._rep.append((str(c), len(sel), float(w.min()), Rs if keep_R else None))
            pos += len(sel)
        self.n = pos
        assert self.n == len(keep)

    def ridge(self, delta):
        return abs(min(self.wmin, 0.0)) + float(delta)

    def whiten(self, M, ridge):
        """(R + ridge I)^(-1/2) M, block by block (symmetric square root)."""
        M = np.asarray(M, float)
        one = M.ndim == 1
        M2 = M[:, None] if one else M
        W = np.empty_like(M2)
        for sl, V, w in self.blocks:
            d = 1.0 / np.sqrt(np.maximum(w + ridge, 1e-12))
            W[sl] = V @ (d[:, None] * (V.T @ M2[sl]))
        return W[:, 0] if one else W

    def sample(self, B, rng):
        """n x B draws from MVN(0, R+): negative eigenvalues set to 0, unit marginal variance."""
        Z = np.empty((self.n, B))
        for sl, V, w in self.blocks:
            wp = np.maximum(w, 0.0)
            sd = np.sqrt((V * V) @ wp)
            E = rng.standard_normal((len(w), B))
            Z[sl] = (V @ (np.sqrt(wp)[:, None] * E)) / np.where(sd > 0, sd, 1.0)[:, None]
        return Z

    def repaired_corr(self, b):
        """Correlation matrix actually sampled from, for block b (diagnostics and tests)."""
        sl, V, w = self.blocks[b]
        wp = np.maximum(w, 0.0)
        C = (V * wp) @ V.T
        s = np.sqrt(np.diag(C))
        s = np.where(s > 0, s, 1.0)
        return C / np.outer(s, s)

    def repair_report(self):
        """Per chromosome: genes, smallest eigenvalue, and how the repair changes correlations above 0.6."""
        rows = []
        for b, (c, n, wmin, Rs) in enumerate(self._rep):
            if Rs is None:
                die("repair_report needs LDBlocks(..., keep_R=True)")
            C = self.repaired_corr(b)
            iu = np.triu_indices(n, 1)
            r0, r1 = Rs[iu], C[iu]
            strong = np.abs(r0) > 0.6
            rows.append(dict(chr=c, n_genes=n, min_eig=wmin, n_strong=int(strong.sum()),
                             mean_abs_change_strong=float(np.abs(r1[strong] - r0[strong]).mean()) if strong.any()
                             else np.nan,
                             mean_ratio_strong=float((r1[strong] / r0[strong]).mean()) if strong.any() else np.nan))
        return rows
