"""Channel-level genetic test.

Model per trait (rows = genes):   z = intercept + internal covariates + B + C + beta * x + e,   Var(e) ~ R
  z   MAGMA gene Z, truncated by MAGMA's outlier rule
  x   score of one channel s->r
  M0    B = detect_breadth, gss_total
  M1f   B = M0 + FLEX(all cell types)       the adjusted model
        FLEX(t) = specificity to t and its quantile-bin indicators (deciles, 95%, 98%), each alone, times isL
        and times isR; plus isL, isR
  M2f   B = M0;  C = FLEX(s), FLEX(r)
  M2    B = M0;  C = spec_s, spec_r, isL, isR, isL*spec_s, isR*spec_r
  M1x   M1f + overall expression level
  M3    M1f + the cell-type-mean score of the same channel
  NODE, NODE_J, ROLE_R, ROLE_L (--role): tests per cell type without a channel score
Generalized least squares with working covariance R + ridge*I by chromosome; one-sided test of beta > 0.

  P_sim    t against B draws z* ~ MVN(0, R+), truncated like z
  P_shift  Freedman-Lane permutation: whitened residuals of the reduced model shifted circularly along the genome
  P_gc     t-distribution tail of t / sd(t*)
  P_maxT   step-down maximum-statistic adjustment within trait and model, from the joint null draws
"""
import os
import re
import zlib

import numpy as np
import pandas as pd
from scipy import linalg as sla
from scipy import stats

from . import magma_io as mio
from .common import bh, close_run, die, log, open_run, parse_regions, read_tsv, winsor_sd, write_tsv, zscore
from .joint import Joint
from .ldcorr import LDBlocks
from .scores import annotation_table, low_detection_genes

BINARY = {"isL", "isR"}
BIN_EDGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
NBIN = len(BIN_EDGES) + 1
BIN = re.compile(r"^([LR]?)bin(\d+):(spec_.+|lvl)$")


class Trait:
    """Gene statistics, internal covariates and LD blocks of one trait, restricted to `universe` (symbols)."""

    def __init__(self, raw, sibling_out, sym_out, universe, size_def="nsnps", drop_regions=(), keep_R=False,
                 drop_genes=()):
        F, cors = mio.parse_genes_raw(raw)
        if sibling_out and sym_out:
            idmap, note = mio.build_id_map(sibling_out, sym_out)
            if idmap is None:
                die("ID map failed for %s: %s" % (raw, note))
        else:
            idmap, note = {g: g for g in F.GENE}, "raw IDs used as symbols"
        sym = F.GENE.map(idmap)
        ok = sym.notna() & sym.isin(set(universe)) & F.ZSTAT.notna()
        ok &= ~sym.where(ok).duplicated(keep="first")
        if drop_regions:
            mb = ((F.START + F.STOP) / 2e6).to_numpy()
            ok &= ~mio.in_regions(F.CHR.to_numpy(), mb, drop_regions)
        self.n_drop_genes = 0
        if drop_genes:
            hit = ok & sym.isin(set(drop_genes))
            self.n_drop_genes = int(hit.sum())
            ok &= ~hit
        keep = np.where(ok.to_numpy())[0]
        if len(keep) < 200:
            die("%s: only %d genes map into the annotation table (%s)" % (raw, len(keep), note))
        self.note = note
        self.sym = sym.to_numpy()[keep].astype(str)
        Fk = F.iloc[keep].reset_index(drop=True)
        self.ld = LDBlocks(F, cors, keep, keep_R=keep_R)
        self.chr = Fk.CHR.astype(str).to_numpy()
        self.mb = ((Fk.START + Fk.STOP) / 2e6).to_numpy(float)
        self.z = mio.truncate_z(Fk.ZSTAT.to_numpy(float))
        self.internal = mio.internal_covariates(Fk, size_def)
        self.n = len(keep)
        self.n_raw = len(F)


class Fitter:
    def __init__(self, trait, X, ridge_delta=0.1, ols=False, transform="trunc5"):
        self.tr = trait
        self.X = X.loc[trait.sym]
        self.ols = ols
        self.ridge = trait.ld.ridge(ridge_delta)
        self.transform = transform
        self._col, self._base, self._fftb = {}, {}, {}
        self.keep_scale = {c for c in X.columns if c.startswith(("Lspec_", "Rspec_"))}
        self.y = self._w(trait.z)

    def _w(self, M):
        return np.asarray(M, float) if self.ols else self.tr.ld.whiten(M, self.ridge)

    def raw_col(self, name):
        """Column before whitening: truncated at mean +- 5 SD; conditioning columns standardized."""
        if name == "(icpt)":
            return np.ones(self.tr.n)
        if name in self.tr.internal:
            return zscore(winsor_sd(self.tr.internal[name]))
        m = BIN.match(name)
        if m:
            v = self.X[m.group(3)].to_numpy(float)
            edges = np.unique(np.quantile(v, BIN_EDGES))
            d = (np.searchsorted(edges, v, side="left") == int(m.group(2))).astype(float)
            return d * self.X["is" + m.group(1)].to_numpy(float) if m.group(1) else d
        v = self.X[name].to_numpy(float)
        if name in BINARY:
            return v
        if self.transform == "log" and (name.startswith(("x:", "ct:", "spec_", "Lspec_", "Rspec_"))):
            v = np.log1p(np.maximum(v, 0.0))
        v = winsor_sd(v)
        return v if name.startswith("x:") or name in self.keep_scale else zscore(v)

    def col(self, name):
        if name not in self._col:
            self._col[name] = self._w(self.raw_col(name))
        return self._col[name]

    @staticmethod
    def _orth(C, names, tol=1e-9):
        """Orthonormal basis of the columns of C; aliased columns are dropped (pivoted QR) and reported."""
        if C.shape[1] == 0:
            return np.zeros((C.shape[0], 0)), []
        nrm = np.linalg.norm(C, axis=0)
        zero = nrm < 1e-300
        Cs = C / np.where(zero, 1.0, nrm)
        Q, Rm, piv = sla.qr(Cs, mode="economic", pivoting=True)
        d = np.abs(np.diag(Rm))
        rank = int((d > tol * max(d[0], 1e-300)).sum()) if len(d) else 0
        dropped = [names[j] for j in piv[rank:]]
        return Q[:, :rank], dropped

    def base(self, names):
        key = tuple(names)
        if key not in self._base:
            C = np.column_stack([self.col(c) for c in names])
            self._base[key] = self._orth(C, list(names))
        return self._base[key]

    def design(self, base_names, cond_names, test_name):
        """Returns a dict, or None with a reason when the tested column is aliased."""
        Qb, drop_b = self.base(base_names)
        if cond_names:
            C = np.column_stack([self.col(c) for c in cond_names])
            n0 = np.linalg.norm(C, axis=0)
            C = C - Qb @ (Qb.T @ C)
            C = C - Qb @ (Qb.T @ C)
            live = np.linalg.norm(C, axis=0) > 1e-7 * np.where(n0 > 0, n0, 1.0)
            names_live = [c for c, k in zip(cond_names, live) if k]
            Qe, drop_e = self._orth(C[:, live], names_live, tol=1e-7)
            drop_e = [c for c, k in zip(cond_names, live) if not k] + drop_e
        else:
            Qe, drop_e = np.zeros((self.tr.n, 0)), []
        x = self.col(test_name)
        icpt = self.col("(icpt)")
        xc = x - icpt * (icpt @ x) / (icpt @ icpt)
        xp = x - Qb @ (Qb.T @ x)
        xp = xp - Qe @ (Qe.T @ xp)
        xp = xp - Qb @ (Qb.T @ xp) - Qe @ (Qe.T @ (xp - Qb @ (Qb.T @ xp)))
        nx2, nc2 = float(xp @ xp), float(xc @ xc)
        if nc2 <= 0 or nx2 < 1e-8 * nc2:
            return None, "tested variable is constant or aliased with the other regressors"
        df = self.tr.n - Qb.shape[1] - Qe.shape[1] - 1
        return dict(bkey=tuple(base_names), Qe=Qe, xp=xp, nx2=nx2, df=df, r2=1.0 - nx2 / nc2,
                    dropped=drop_b + drop_e, sd_x=float(np.std(self.raw_col(test_name)))), ""

    def fit(self, D):
        Qb, _ = self.base(D["bkey"])
        y = self.y
        pb, pe = Qb.T @ y, D["Qe"].T @ y
        num = float(D["xp"] @ y)
        ss = float(y @ y - pb @ pb - pe @ pe - num * num / D["nx2"])
        s = np.sqrt(max(ss, 0.0) / D["df"])
        beta = num / D["nx2"]
        se = s / np.sqrt(D["nx2"])
        D["resid"] = y - Qb @ pb - D["Qe"] @ pe
        return dict(beta=beta, se=se, t=beta / se, beta_std=beta * D["sd_x"])

    def tstats(self, Y, designs):
        """t statistic of every design for each column of the (already whitened) n x b matrix Y."""
        Y = Y[:, None] if Y.ndim == 1 else Y
        yy = np.einsum("ij,ij->j", Y, Y)
        pb2 = {}
        for bk in {D["bkey"] for D in designs.values()}:
            P = self.base(bk)[0].T @ Y
            pb2[bk] = np.einsum("ij,ij->j", P, P)
        out = {}
        for k, D in designs.items():
            PE = D["Qe"].T @ Y
            num = D["xp"] @ Y
            ss = yy - pb2[D["bkey"]] - np.einsum("ij,ij->j", PE, PE) - num * num / D["nx2"]
            out[k] = num / (np.sqrt(np.maximum(ss, 1e-300) / D["df"]) * np.sqrt(D["nx2"]))
        return out

    def null_draws(self, b, rng):
        """b whitened draws of the null gene statistic."""
        return self._w(mio.truncate_z(self.tr.ld.sample(b, rng)))

    def simulate(self, designs, tobs, B, chunk, rng, keep=False):
        """Over B null draws: {key: (n_ge, sum_t, sum_t2)}; with keep=True also the keys and the B x n matrix of null t
        statistics."""
        acc = {k: [0, 0.0, 0.0] for k in designs}
        keys = list(designs)
        M = np.empty((B, len(keys))) if keep else None
        done = 0
        while done < B:
            b = min(chunk, B - done)
            T = self.tstats(self.null_draws(b, rng), designs)
            for j, k in enumerate(keys):
                t = T[k]
                a = acc[k]
                if tobs is not None:
                    a[0] += int((t >= tobs[k]).sum())
                a[1] += float(t.sum())
                a[2] += float((t * t).sum())
                if keep:
                    M[done:done + b, j] = t
            done += b
        if keep:
            return acc, keys, M
        return acc

    def resid(self, D, y):
        """Residual of the reduced model (all regressors except the tested one)."""
        Qb = self.base(D["bkey"])[0]
        return y - Qb @ (Qb.T @ y) - D["Qe"] @ (D["Qe"].T @ y)

    def shift_null(self, D, kmin, r=None, cache=None):
        """t statistics of all circular shifts k in [kmin, n-kmin] of the reduced-model residual."""
        n = self.tr.n
        if 2 * kmin >= n:
            die("--kmin %d leaves no shift for %d genes" % (kmin, n))
        r = D["resid"] if r is None else r
        Qb = self.base(D["bkey"])[0]
        shared = cache is not None and D["Qe"].shape[1] == 0
        if shared and D["bkey"] in cache:
            Fr, proj2, rr = cache[D["bkey"]]
        else:
            Fr = np.conj(np.fft.rfft(r))
            if D["bkey"] not in self._fftb:
                self._fftb[D["bkey"]] = np.fft.rfft(Qb, axis=0)
            Cb = np.fft.irfft(self._fftb[D["bkey"]] * Fr[:, None], n, axis=0)
            proj2 = np.einsum("ij,ij->i", Cb, Cb)
            rr = float(r @ r)
            if shared:
                cache[D["bkey"]] = (Fr, proj2, rr)
        if "_Fx" not in D:
            D["_Fx"] = np.fft.rfft(D["xp"])
            D["_Fe"] = np.fft.rfft(D["Qe"], axis=0) if D["Qe"].shape[1] else None
        num = np.fft.irfft(D["_Fx"] * Fr, n)
        p2 = proj2
        if D["_Fe"] is not None:
            Ce = np.fft.irfft(D["_Fe"] * Fr[:, None], n, axis=0)
            p2 = proj2 + np.einsum("ij,ij->i", Ce, Ce)
        ss = rr - p2 - num * num / D["nx2"]
        t = num / (np.sqrt(np.maximum(ss, 1e-300) / D["df"]) * np.sqrt(D["nx2"]))
        k = np.arange(n)
        return t[(k >= kmin) & (k <= n - kmin)]


def flex_terms(types):
    """Role indicators and, per cell type, specificity (linear and binned), alone and times each role."""
    out = ["isL", "isR"]
    for t in types:
        out += ["spec_%s" % t, "Lspec_%s" % t, "Rspec_%s" % t]
        for pre in ("", "L", "R"):
            out += ["%sbin%d:spec_%s" % (pre, j, t) for j in range(1, NBIN)]
    return out


def level_terms():
    """Overall expression level (linear and binned), alone and times each role: the extra terms of M1x."""
    out = ["lvl", "Llvl", "Rlvl"]
    for pre in ("", "L", "R"):
        out += ["%sbin%d:lvl" % (pre, j) for j in range(1, NBIN)]
    return out


def model_spec(model, s, r, types, has_ct):
    """(base columns, conditioning columns, tested column)."""
    b0 = ["detect_breadth", "gss_total"]
    node = list(dict.fromkeys(["spec_%s" % s, "spec_%s" % r, "isL", "isR", "Lspec_%s" % s, "Rspec_%s" % r]))
    allspec = ["spec_%s" % t for t in types]
    x = "x:%s->%s" % (s, r)
    if model == "M0":
        return b0, [], x
    if model == "M1":
        return b0 + allspec, [], x
    if model == "M2":
        return b0, node, x
    if model == "M2a":
        return b0 + allspec, ["isL", "isR", "Lspec_%s" % s, "Rspec_%s" % r], x
    if model == "M2f":
        return b0, flex_terms(list(dict.fromkeys([s, r]))), x
    if model == "M1f":
        return b0 + flex_terms(types), [], x
    if model == "M1x":
        return b0 + flex_terms(types) + level_terms(), [], x
    if model == "M3":
        if not has_ct:
            die("model M3 needs --ct_score_file")
        return b0 + flex_terms(types), ["ct:%s->%s" % (s, r)], x
    die("unknown model %s" % model)


def build_designs(fit, trait_name, types, channels, names, models, role, score_name="score", swap=False):
    """All tests of one trait: {key: design}, {key: descriptive columns}; key = (unit, model)."""
    pre = ["(icpt)"] + list(fit.tr.internal)
    designs, meta = {}, {}
    has_ct = any(c.startswith("ct:") for c in fit.X.columns)
    for ch in channels:
        s, r = ch.split("->")
        for m in models:
            b, c, x = model_spec(m, s, r, types, has_ct)
            key = (ch, m)
            if swap:
                fixed = [v for v in b + c if v not in ("detect_breadth", "gss_total") and not v.startswith("ct:")]
                D, why = fit.design(pre + fixed, [v for v in b + c if v not in fixed], x)
            else:
                D, why = fit.design(pre + b, c, x)
            meta[key] = dict(trait=trait_name, score=score_name, unit=ch, sender=names.get(s, s),
                             receiver=names.get(r, r), model=m)
            if D is None:
                meta[key]["note"] = why
                continue
            designs[key] = D
    if role:
        for t in types:
            for m, test, other in (("ROLE_R", "Rspec_%s" % t, "Lspec_%s" % t),
                                   ("ROLE_L", "Lspec_%s" % t, "Rspec_%s" % t)):
                key = ("type_%s" % t, m)
                D, why = fit.design(pre, ["spec_%s" % t, "isL", "isR", other], test)
                meta[key] = dict(trait=trait_name, score=score_name, unit="type_%s" % t,
                                 sender=names.get(t, t) if m == "ROLE_L" else "",
                                 receiver=names.get(t, t) if m == "ROLE_R" else "", model=m)
                if D is None:
                    meta[key]["note"] = why
                    continue
                designs[key] = D
            others = ["spec_%s" % u for u in types if u != t]
            for m, cond in (("NODE", []), ("NODE_J", others)):
                key = ("type_%s" % t, m)
                D, why = fit.design(pre, cond, "spec_%s" % t)
                meta[key] = dict(trait=trait_name, score=score_name, unit="type_%s" % t, sender=names.get(t, t),
                                 receiver=names.get(t, t), model=m)
                if D is None:
                    meta[key]["note"] = why
                    continue
                designs[key] = D
    return designs, meta


def drivers(fit, D, o, top=15, locus_mb=2.0):
    """Top genes and loci by their contribution to a test statistic (descriptive)."""
    tr = fit.tr
    c = D["xp"] * fit.y / (o["se"] * D["nx2"])
    locus = np.array(["%s:%d" % (ch, int(mb // locus_mb) * int(locus_mb)) for ch, mb in zip(tr.chr, tr.mb)])
    L = pd.Series(c).groupby(locus).sum().sort_values(ascending=False)
    order = np.argsort(-c)[:top]
    rows = [dict(kind="gene", rank=k + 1, name=tr.sym[i], chr=tr.chr[i], mb=round(float(tr.mb[i]), 2),
                 z=float(tr.z[i]), contribution=float(c[i])) for k, i in enumerate(order)]
    rows += [dict(kind="locus_%gMb" % locus_mb, rank=k + 1, name=nm, chr=nm.split(":")[0],
                  mb=float(nm.split(":")[1]), z=np.nan, contribution=float(v)) for k, (nm, v) in
             enumerate(L.head(5).items())]
    summ = dict(top_gene=tr.sym[order[0]], top_locus=str(L.index[0]), t_minus_top_locus=float(o["t"] - L.iloc[0]),
                t_minus_top10_genes=float(o["t"] - c[order[:10]].sum()))
    return rows, summ


def analyse(trait_name, tr, X, types, channels, names, models, role, B, chunk, ridge_delta, ols, transform,
            kmin, seed, do_shift=True, score_name="score"):
    fit = Fitter(tr, X, ridge_delta, ols, transform)
    designs, meta = build_designs(fit, trait_name, types, channels, names, models, role, score_name)
    rows = []
    obs = {k: fit.fit(D) for k, D in designs.items()}
    tobs = {k: v["t"] for k, v in obs.items()}
    rng = np.random.default_rng([int(seed), zlib.crc32(trait_name.encode())])
    acc, J, pmax, prev = {}, None, {}, {}
    if B > 0:
        acc, keys, M = fit.simulate(designs, tobs, B, chunk, rng, keep=True)
        J = Joint(keys, M, types)
        u = J.standardise(tobs)
        pmax = dict(zip(keys, J.maxt(u)))
        prev = dict(zip(keys, J.reverse(u)))
    shift_cache, drv_rows = {}, []
    for key, m in meta.items():
        row = dict(m)
        row["n_genes"] = tr.n
        if key in designs:
            D, o = designs[key], obs[key]
            row.update(beta=o["beta"], beta_std=o["beta_std"], se=o["se"], t=o["t"], df=D["df"],
                       P_t=float(stats.t.sf(o["t"], D["df"])), r2_other=D["r2"],
                       n_dropped=len(D["dropped"]),
                       dropped=";".join(D["dropped"][:6]) + (";..." if len(D["dropped"]) > 6 else ""), note="")
            if B > 0:
                nge, s1, s2 = acc[key]
                mu = s1 / B
                sd = np.sqrt(max(s2 / B - mu * mu, 1e-300))
                row.update(P_sim=(1 + nge) / (B + 1), sim_mean=mu, sim_sd=sd,
                           P_gc=float(stats.t.sf((o["t"] - mu) / sd, D["df"])), B=B,
                           P_maxT=float(pmax[key]), P_fwd_gt_rev=float(prev[key]))
            if o["t"] > 2.3263 and not key[1].startswith(("ROLE", "NODE")):
                dr, summ = drivers(fit, D, o)
                row.update(summ)
                drv_rows += [dict(trait=trait_name, unit=key[0], sender=m["sender"], receiver=m["receiver"],
                                  model=key[1], t=o["t"], **r) for r in dr]
            if do_shift:
                ts = fit.shift_null(D, kmin, cache=shift_cache)
                row.update(P_shift=(1 + int((ts >= o["t"]).sum())) / (len(ts) + 1), n_shift=len(ts),
                           shift_sd=float(ts.std()))
        rows.append(row)
    res = pd.DataFrame(rows)
    pcol = "P_sim" if B > 0 else "P_t"
    if pcol in res.columns:
        res["q_" + pcol[2:]] = res.groupby("model")[pcol].transform(lambda v: bh(v.to_numpy()))
        res["P_primary"] = pcol
    fit.driver_table = pd.DataFrame(drv_rows)
    fit.hub_table = pd.DataFrame()
    if J is not None and J.hubs:
        H = pd.DataFrame(J.hub(u, names))
        H.insert(0, "score", score_name)
        H.insert(0, "trait", trait_name)
        H["B"] = B
        fit.hub_table = H
    return res, fit


def compare_magma(res, table, trait):
    """Agreement of M0 with MAGMA gene-property results for the same scores."""
    M = read_tsv(table)
    M.columns = [c if c == "trait" else c.upper() for c in M.columns]
    if "trait" not in M.columns or "P" not in M.columns:
        return "MAGMA comparison skipped: %s has no 'trait' or 'P' column" % table
    vc = "VARIABLE" if "VARIABLE" in M.columns else M.columns[0]
    M = M[M.trait.astype(str) == trait]
    M = M.assign(unit=M[vc].astype(str).str.replace(r"^ch_(\d+)_(\d+)$", r"\1->\2", regex=True),
                 P=pd.to_numeric(M.P, errors="coerce")).dropna(subset=["P"]).drop_duplicates("unit")
    keep = ["unit", "P"] + [c for c in ("BETA", "SE") if c in M.columns]
    r0 = res[res.model == "M0"].assign(unit=lambda d: d.unit.astype(str)).merge(M[keep], on="unit")
    if len(r0) < 3:
        return "MAGMA comparison: fewer than 3 channels in common"
    a, b = -np.log10(r0.P_t.clip(lower=1e-300)), -np.log10(r0.P.clip(lower=1e-300))
    rho = stats.spearmanr(a, b)[0]
    extra = ""
    if "BETA" in r0.columns and "SE" in r0.columns:
        tp = pd.to_numeric(r0.BETA, errors="coerce") / pd.to_numeric(r0.SE, errors="coerce")
        ok = np.isfinite(tp) & (pd.to_numeric(r0.BETA, errors="coerce").abs() > 0)
        extra = ("; Pearson of t %.3f; median ratio of coefficients (here / MAGMA) %.3f, of standard errors %.3f"
                 % (np.corrcoef(r0.t[ok], tp[ok])[0, 1],
                    float(np.median(r0.beta[ok] / pd.to_numeric(r0.BETA, errors="coerce")[ok])),
                    float(np.median(r0.se[ok] / pd.to_numeric(r0.SE, errors="coerce")[ok]))))
    return ("M0 vs MAGMA (%d channels): Spearman of -log10 P %.3f; median |difference| %.3f; largest "
            "%.3f%s. The two are different GLS estimators of the same coefficient (MAGMA's own treatment of the "
            "gene-gene correlation vs R + ridge here): coefficient and SE ratios near 1 are the check; "
            "channel-by-channel P values differ by estimation noise."
            % (len(r0), rho, float(np.median(np.abs(a - b))), float(np.max(np.abs(a - b))), extra))


def run(a):
    files = mio.trait_files(a.trait, a.manifest, a.raw_map, a.raw_dir, a.data_root)
    out = os.path.join(a.out_dir, a.score_name, a.trait)
    params = dict(trait=a.trait, score=os.path.abspath(a.score_file), score_name=a.score_name,
                  nodes=os.path.abspath(a.nodes_dir), models=a.models, role=a.role, B=a.B,
                  ridge_delta=a.ridge_delta, ols=a.ols, transform=a.transform, kmin=a.kmin, seed=a.seed,
                  drop_regions=a.drop_regions, clean_roles=a.clean_roles, mode=a.mode, min_det=a.min_det,
                  ct=os.path.abspath(a.ct_score_file) if a.ct_score_file else "", channels=a.channels)
    rec = open_run(out, "channel", params, [a.score_file, files["raw"], files["sym_out"],
                                            os.path.join(a.nodes_dir, "node_spec.tsv"),
                                            os.path.join(a.nodes_dir, "lr_pairs_in_data.tsv")])
    X, types, channels = annotation_table(a.score_file, a.nodes_dir, a.mode, a.resource_clean, a.clean_roles,
                                          a.ct_score_file)
    ct = pd.read_csv(os.path.join(a.nodes_dir, "celltypes.tsv"), sep="\t", dtype=str, keep_default_na=False)
    names = dict(zip(ct.code, ct.name))
    if a.channels and a.channels != "ALL":
        inv = {v: k for k, v in names.items()}
        want = []
        for tok in a.channels.split(","):
            s, r = tok.strip().split("->")
            want.append("%s->%s" % (inv.get(s, s), inv.get(r, r)))
        missing = [c for c in want if c not in channels]
        if missing:
            die("channels not in the score file: %s" % missing)
        channels = want
    tr = Trait(files["raw"], files["sibling_out"], files["sym_out"], X.index,
               drop_regions=parse_regions(a.drop_regions), drop_genes=low_detection_genes(a.nodes_dir, a.min_det))
    if a.min_det > 0:
        log("[channel] --min_det %g: %d ligand/receptor genes detected in < %g of the cells of every cell type "
            "are left out" % (a.min_det, tr.n_drop_genes, a.min_det))
    log("[channel] %s / %s: %d of %d genes of the .genes.raw are analysed (%s); %d channels; models %s; "
        "ridge %.3f (min eigenvalue %.3f)" % (a.trait, a.score_name, tr.n, tr.n_raw, tr.note, len(channels),
                                              a.models, tr.ld.ridge(a.ridge_delta), tr.ld.wmin))
    res, fit = analyse(a.trait, tr, X, types, channels, names, a.models.split(","), a.role, a.B, a.chunk,
                       a.ridge_delta, a.ols, a.transform, a.kmin, a.seed, not a.no_shift, a.score_name)
    write_tsv(res, os.path.join(out, "channel_test.tsv"))
    if len(fit.hub_table):
        write_tsv(fit.hub_table, os.path.join(out, "hub_test.tsv"))
    if len(fit.driver_table):
        write_tsv(fit.driver_table, os.path.join(out, "channel_drivers.tsv"))
    msg = ""
    if a.magma_table and os.path.exists(a.magma_table):
        msg = compare_magma(res, a.magma_table, a.trait)
        log("[channel] " + msg)
    close_run(out, rec, n_genes=tr.n, magma_agreement=msg)
    show = res[res.model.isin(["M0", "M1f"])].sort_values("P_t").head(8)
    log(show[[c for c in ("unit", "sender", "receiver", "model", "beta_std", "t", "P_t", "P_sim", "P_shift",
                          "r2_other") if c in show.columns]].to_string(index=False))


def ld_report(a):
    """Per chromosome: smallest eigenvalue of the gene-gene correlation and what clipping does to it."""
    files = mio.trait_files(a.trait, a.manifest, a.raw_map, a.raw_dir, a.data_root)
    F, cors = mio.parse_genes_raw(files["raw"])
    ld = LDBlocks(F, cors, np.arange(len(F)), keep_R=True)
    R = pd.DataFrame(ld.repair_report())
    R.insert(0, "trait", a.trait)
    write_tsv(R, a.out)
    log(R.round(4).to_string(index=False))
    log("ridge used for whitening at delta 0.1: %.3f" % ld.ridge(0.1))
