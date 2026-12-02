"""Tests on the joint null distribution of a trait's statistics (the B draws that give P_sim).

Every statistic is standardized by the mean and SD of its own null distribution.
  P_maxT        step-down maximum-statistic adjustment within a model: family-wise error
  P_fwd_gt_rev  a channel against its reverse, one-sided
  hub           per cell type: mean statistic into it (P_level), into minus out of it (P_diff),
                P_iut = max of the two, Holm over cell types; the sender rows are the mirror image
"""
import numpy as np

from .common import holm

HUB_MODELS_SKIP = ("ROLE_R", "ROLE_L", "NODE", "NODE_J")


def stepdown_maxt(u, U):
    """u: (m,) observed standardized statistics; U: (B, m) null draws. Returns adjusted P."""
    u = np.asarray(u, float)
    m = len(u)
    if m == 0:
        return np.zeros(0)
    order = np.argsort(-u, kind="mergesort")
    Q = np.maximum.accumulate(U[:, order[::-1]], axis=1)[:, ::-1]
    p = (1.0 + (Q >= u[order][None, :]).sum(axis=0)) / (U.shape[0] + 1.0)
    p = np.maximum.accumulate(p)
    out = np.empty(m)
    out[order] = p
    return out


def _upper(sorted_null, x):
    """(1 + number of null values >= x) / (B + 1)."""
    B = len(sorted_null)
    return (1.0 + B - np.searchsorted(sorted_null, x, side="left")) / (B + 1.0)


class Joint:
    """keys: list of (unit, model) in the column order of M. M: (B, n) null t statistics (overwritten)."""

    def __init__(self, keys, M, types, min_pairs=3):
        self.keys = list(keys)
        self.B = M.shape[0]
        self.mu = M.mean(axis=0)
        self.sd = np.maximum(M.std(axis=0), 1e-12)
        M -= self.mu
        M /= self.sd
        self.U = M
        self.idx = {k: i for i, k in enumerate(self.keys)}
        self.models = list(dict.fromkeys(k[1] for k in self.keys))
        self.fam = {m: np.array([i for i, k in enumerate(self.keys) if k[1] == m]) for m in self.models}
        self.hubs = []
        for m in self.models:
            if m in HUB_MODELS_SKIP:
                continue
            for r in types:
                fi, ri = [], []
                for s in types:
                    a, b = ("%s->%s" % (s, r), m), ("%s->%s" % (r, s), m)
                    if s != r and a in self.idx and b in self.idx:
                        fi.append(self.idx[a])
                        ri.append(self.idx[b])
                if len(fi) < min_pairs:
                    continue
                nin, nout = self.U[:, fi].mean(axis=1), self.U[:, ri].mean(axis=1)
                self.hubs.append(dict(model=m, type=r, fi=np.array(fi), ri=np.array(ri), nin=np.sort(nin),
                                      nout=np.sort(nout), ndiff=np.sort(nin - nout)))

    def standardise(self, t):
        """t: dict key -> observed t, or an array in key order."""
        if isinstance(t, dict):
            t = np.array([t[k] for k in self.keys], float)
        return (np.asarray(t, float) - self.mu) / self.sd

    def maxt(self, u):
        """Step-down maxT-adjusted P of every test, within its model."""
        out = np.full(len(self.keys), np.nan)
        for m, ix in self.fam.items():
            out[ix] = stepdown_maxt(u[ix], self.U[:, ix])
        return out

    def reverse(self, u):
        """P of 'forward > reverse' for every heterotypic channel test."""
        out = np.full(len(self.keys), np.nan)
        for i, (unit, m) in enumerate(self.keys):
            if "->" not in unit:
                continue
            s, r = unit.split("->")
            j = self.idx.get(("%s->%s" % (r, s), m))
            if s == r or j is None:
                continue
            d = self.U[:, i] - self.U[:, j]
            out[i] = (1.0 + (d >= u[i] - u[j]).sum()) / (self.B + 1.0)
        return out

    def hub(self, u, names=None):
        """Rows of the hub table for one vector of observed statistics."""
        names = names or {}
        rows = []
        for h in self.hubs:
            a, b = u[h["fi"]], u[h["ri"]]
            i, o = float(a.mean()), float(b.mean())
            base = dict(model=h["model"], type=names.get(h["type"], h["type"]), n_pairs=len(a))
            rows.append(dict(base, role="receiver", in_mean=i, out_mean=o, diff=i - o, n_in_gt_out=int((a > b).sum()),
                             P_level=_upper(h["nin"], i), P_diff=_upper(h["ndiff"], i - o)))
            rows.append(dict(base, role="sender", in_mean=i, out_mean=o, diff=o - i, n_in_gt_out=int((a > b).sum()),
                             P_level=_upper(h["nout"], o), P_diff=_upper(-h["ndiff"][::-1], o - i)))
        for x in rows:
            x["P_iut"] = max(x["P_level"], x["P_diff"])
        for m in {x["model"] for x in rows}:
            for role in ("receiver", "sender"):
                sel = [x for x in rows if x["model"] == m and x["role"] == role]
                for x, p in zip(sel, holm([x["P_iut"] for x in sel])):
                    x["P_iut_holm"] = float(p)
        return rows
