"""Pair-level genetic tests over a family of ligand-receptor pairs defined from expression.

Family: unordered gene pairs of the requested resource classes whose ligand and receptor are detected (rate >=
--det_min) in the sender and receiver type of at least one heterotypic channel in >= --min_sec sections; genes in
--drop_regions, pairs within --min_sep_mb and genes without a statistic are excluded.

Two-end test: MAGMA gene P values of the family genes are Holm-adjusted; P_two_end = max of the two adjusted
values of a pair.
Pairing tests: T_min = min(z_L, z_R) and T_sum = (z_L + z_R)/sqrt(2) against permutations of gene labels within
the family, with the maximum statistic over pairs.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

from . import magma_io as mio
from .common import bh, close_run, die, log, open_run, parse_regions, write_tsv
from .resource import PRIMARY_CLASSES, load_clean

TOL = 1e-10


def family_from_nodes(nodes_dir, clean, det_min, min_sec, mode="paracrine", homotypic=False, sender="",
                      receiver=""):
    """Active (ligand, receptor, channel) triplets from the per-section detection rates."""
    Z = np.load(os.path.join(nodes_dir, "det_by_section.npz"), allow_pickle=False)
    det, genes, cts = Z["det"], [str(g) for g in Z["genes"]], [str(c) for c in Z["cts"]]
    S, T, _ = det.shape
    if min_sec > S:
        die("--min_sec %d exceeds the number of sections (%d)" % (min_sec, S))
    gi = {g: i for i, g in enumerate(genes)}
    lr = pd.read_csv(os.path.join(nodes_dir, "lr_pairs_in_data.tsv"), sep="\t", dtype=str, keep_default_na=False)
    cls = {(a, b): c for a, b, c in zip(clean.ligand, clean.receptor, clean.pair_class)}
    lr = lr[[(a, b) in cls for a, b in zip(lr.ligand, lr.receptor)]].drop_duplicates(["ligand", "receptor"])
    lr = lr[lr.ligand.isin(gi) & lr.receptor.isin(gi)]
    if not len(lr):
        die("no pair of the cleaned resource is present in the data")
    iL = np.array([gi[g] for g in lr.ligand])
    iR = np.array([gi[g] for g in lr.receptor])
    on = np.nan_to_num(det, nan=0.0) >= det_min
    rows = []
    d0 = np.nan_to_num(det, nan=0.0)
    cells = d0 * Z["ncell"][:, :, None] if "ncell" in Z.files else np.full(det.shape, np.nan)
    for s in range(T):
        if sender and cts[s] != sender:
            continue
        for r in range(T):
            if (s == r and not homotypic) or (receiver and cts[r] != receiver):
                continue
            n_on = (on[:, s, :][:, iL] & on[:, r, :][:, iR]).sum(axis=0)
            jj = np.where(n_on >= min_sec)[0]
            if not len(jj):
                continue
            dl, dr = np.median(d0[:, s, :][:, iL[jj]], axis=0), np.median(d0[:, r, :][:, iR[jj]], axis=0)
            cl, cr = np.median(cells[:, s, :][:, iL[jj]], axis=0), np.median(cells[:, r, :][:, iR[jj]], axis=0)
            for k, j in enumerate(jj):
                rows.append((lr.ligand.iloc[j], lr.receptor.iloc[j], "%s->%s" % (cts[s], cts[r]), int(n_on[j]),
                             float(dl[k]), float(dr[k]), float(cl[k]), float(cr[k])))
    F = pd.DataFrame(rows, columns=["ligand", "receptor", "channel", "n_sections", "det_L", "det_R", "cells_L", "cells_R"])
    F["pair_class"] = [cls[(a, b)] for a, b in zip(F.ligand, F.receptor)]
    return F


def family_from_percell(percell, clean, min_sec, names):
    d = pd.read_csv(percell, sep="\t", dtype=str, keep_default_na=False)
    if "direction" in d.columns:
        d = d[d.direction == "fwd"]
    need = {"ligand", "receptor", "channel"}
    if not need <= set(d.columns):
        die("%s: need columns ligand, receptor, channel" % percell)
    sc = next((c for c in ("sample", "section") if c in d.columns), None)
    g = d.groupby(["ligand", "receptor", "channel"])
    F = (g[sc].nunique() if sc else g.size()).rename("n_sections").reset_index()
    F = F[F.n_sections >= min_sec]
    from .common import parse_channel
    def nm(c):
        p = parse_channel(c)
        return "%s->%s" % (names.get(p[0], p[0]), names.get(p[1], p[1])) if p else str(c)
    F["channel"] = F.channel.map(nm)
    cls = {(a, b): c for a, b, c in zip(clean.ligand, clean.receptor, clean.pair_class)}
    F["pair_class"] = [cls.get((a, b), "") for a, b in zip(F.ligand, F.receptor)]
    return F[F.pair_class != ""].reset_index(drop=True)


def collapse(F, Zg, min_sep_mb):
    """Triplets -> one row per unordered gene pair with both genes in Zg; returns (pairs, exclusion counts)."""
    cnt = {}
    F = F[F.ligand != F.receptor]
    ok = F.ligand.isin(Zg.index) & F.receptor.isin(Zg.index)
    cnt["pairs_without_gene_statistic_or_in_dropped_region"] = int(
        F[~ok].drop_duplicates(["ligand", "receptor"]).shape[0])
    F = F[ok].copy()
    F["a"] = np.where(F.ligand < F.receptor, F.ligand, F.receptor)
    F["b"] = np.where(F.ligand < F.receptor, F.receptor, F.ligand)
    rank = {c: i for i, c in enumerate(PRIMARY_CLASSES)}
    rows = []
    for (a, b), g in F.groupby(["a", "b"], sort=True):
        g = g.sort_values(["n_sections", "channel"], ascending=[False, True])
        first = g.iloc[0]
        both = g[["ligand", "receptor"]].drop_duplicates().shape[0] > 1
        rows.append(dict(ligand=first.ligand, receptor=first.receptor, both_orientations=both,
                         pair_class=min(g.pair_class, key=lambda c: rank.get(c, 99)),
                         n_channels=g.channel.nunique(), channels=";".join(pd.unique(g.channel)[:12])))
    P = pd.DataFrame(rows)
    if not len(P):
        die("the family is empty after matching genes to the gene statistics")
    cl, cr = Zg.chr.reindex(P.ligand).to_numpy(), Zg.chr.reindex(P.receptor).to_numpy()
    ml, mr = Zg.mb.reindex(P.ligand).to_numpy(), Zg.mb.reindex(P.receptor).to_numpy()
    near = (cl == cr) & (np.abs(ml - mr) < min_sep_mb)
    cnt["pairs_same_locus"] = int(near.sum())
    return P[~near].reset_index(drop=True), cnt


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p, kind="mergesort")
    m = len(p)
    adj = np.minimum(np.maximum.accumulate(p[o] * (m - np.arange(m))), 1.0)
    out = np.empty(m)
    out[o] = adj
    return out


def exact_min_p(z, tmin):
    """P(min of two distinct draws without replacement from z >= t), for each t."""
    n = len(z)
    zs = np.sort(z)
    k = n - np.searchsorted(zs, np.asarray(tmin) - TOL, side="left")
    return k * (k - 1.0) / (n * (n - 1.0))


def exact_sum_p(z, s):
    """P(z_i + z_j >= s) over ordered pairs i != j, for each s (s on the scale z_i + z_j)."""
    n = len(z)
    zs = np.sort(z)
    s = np.atleast_1d(np.asarray(s, float))
    out = np.empty(len(s))
    for lo in range(0, len(s), 256):
        blk = s[lo:lo + 256, None] - TOL
        cntj = n - np.searchsorted(zs, (blk - zs[None, :]).ravel(), side="left").reshape(blk.shape[0], n)
        self_ = (2 * zs[None, :] >= blk)
        out[lo:lo + 256] = (cntj.sum(1) - self_.sum(1)) / (n * (n - 1.0))
    return out


def permute_within(z, strata, B, rng):
    """B x n matrix; each row is z with its entries permuted within strata (strata=None: over all genes)."""
    Zp = np.tile(z, (B, 1))
    if strata is None:
        return rng.permuted(Zp, axis=1)
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        if len(idx) > 1:
            Zp[:, idx] = rng.permuted(Zp[:, idx], axis=1)
    return Zp


def pairing_test(z, iL, iR, B, rng, strata=None, q_top=(0.05, 0.10), chunk=500):
    """Pairing tests. z: residualized statistics of the n family genes; iL, iR: indices of the m pairs."""
    n = len(z)
    tmin = np.minimum(z[iL], z[iR])
    ssum = z[iL] + z[iR]
    thr = [np.sort(z)[::-1][max(int(np.ceil(q * n)) - 1, 0)] for q in q_top]
    conc_obs = [int(((z[iL] >= t) & (z[iR] >= t)).sum()) for t in thr]
    ge_min, ge_sum = np.zeros(len(iL), int), np.zeros(len(iL), int)
    mc_min, mc_sum = np.zeros(len(iL), int), np.zeros(len(iL), int)
    conc_ge, conc_sum = np.zeros(len(q_top), int), np.zeros(len(q_top))
    done = 0
    while done < B:
        b = min(chunk, B - done)
        Zp = permute_within(z, strata, b, rng)
        a, c = Zp[:, iL], Zp[:, iR]
        tm, ts = np.minimum(a, c), a + c
        ge_min += (tm.max(axis=1)[:, None] >= tmin[None, :] - TOL).sum(axis=0)
        ge_sum += (ts.max(axis=1)[:, None] >= ssum[None, :] - TOL).sum(axis=0)
        mc_min += (tm >= tmin[None, :] - TOL).sum(axis=0)
        mc_sum += (ts >= ssum[None, :] - TOL).sum(axis=0)
        for j, t in enumerate(thr):
            k = ((a >= t) & (c >= t)).sum(axis=1)
            conc_ge[j] += int((k >= conc_obs[j]).sum())
            conc_sum[j] += float(k.sum())
        done += b
    res = dict(T_min=tmin, T_sum=ssum / np.sqrt(2.0),
               P_maxT_min=(1 + ge_min) / (B + 1.0), P_maxT_sum=(1 + ge_sum) / (B + 1.0),
               P_mc_min=(1 + mc_min) / (B + 1.0), P_mc_sum=(1 + mc_sum) / (B + 1.0))
    if strata is None:
        res["P_perm_min"], res["P_perm_sum"] = exact_min_p(z, tmin), exact_sum_p(z, ssum)
    else:
        res["P_perm_min"], res["P_perm_sum"] = res["P_mc_min"], res["P_mc_sum"]
    conc = [dict(top_q=q, threshold_z=float(t), observed=conc_obs[j], expected=conc_sum[j] / B,
                 P=(1 + conc_ge[j]) / (B + 1.0)) for j, (q, t) in enumerate(zip(q_top, thr))]
    return res, conc


def two_end_test(p_gene, iL, iR):
    """Two-end test. p_gene: MAGMA gene P of the n family genes."""
    h = holm(p_gene)
    return dict(P_holm_L=h[iL], P_holm_R=h[iR], P_two_end=np.maximum(h[iL], h[iR]),
                P_iut=np.maximum(p_gene[iL], p_gene[iR]))


def degree_strata(iL, iR, n, n_strata):
    if n_strata <= 1:
        return None
    deg = np.bincount(np.r_[iL, iR], minlength=n)
    edges = np.unique(np.quantile(deg, np.linspace(0, 1, n_strata + 1)[1:-1]))
    return np.searchsorted(edges, deg, side="left")


def gene_table(genes_out, drop_regions):
    G = mio.read_genes_out(genes_out)
    Zg, n_drop = mio.residualized_z(G, drop_regions)
    if Zg.P.isna().all():
        Zg["P"] = stats.norm.sf(Zg.z_raw)
        log("  [pair] the .genes.out has no P column; P = 1 - Phi(ZSTAT)")
    return Zg, n_drop


def run(a):
    man = mio.read_manifest(a.manifest)
    if a.trait not in man:
        die("trait '%s' is not in %s" % (a.trait, a.manifest))
    gout = mio.resolve(man[a.trait], a.data_root)
    out = os.path.join(a.out_dir, a.trait)
    classes = tuple(a.classes.split(","))
    params = dict(trait=a.trait, nodes=os.path.abspath(a.nodes_dir), classes=classes, det_min=a.det_min,
                  min_sec=a.min_sec, drop_regions=a.drop_regions, min_sep_mb=a.min_sep_mb, B=a.B, seed=a.seed,
                  percell=a.percell, homotypic=a.homotypic, sender=a.sender, receiver=a.receiver,
                  n_strata=a.n_strata, alpha=a.alpha, mode=a.mode)
    rec = open_run(out, "pair", params, [gout, a.resource_clean, a.percell])
    clean = load_clean(a.resource_clean, classes)
    ct = pd.read_csv(os.path.join(a.nodes_dir, "celltypes.tsv"), sep="\t", dtype=str, keep_default_na=False)
    names = dict(zip(ct.code, ct.name))
    if a.percell:
        F = family_from_percell(a.percell, clean, a.min_sec, names)
        src = "per-cell table %s" % a.percell
    else:
        F = family_from_nodes(a.nodes_dir, clean, a.det_min, a.min_sec, a.mode, a.homotypic, a.sender, a.receiver)
        src = "detection >= %g in >= %d sections" % (a.det_min, a.min_sec)
    if a.sender or a.receiver:
        log("  [pair] WARNING: the family is restricted to sender '%s' / receiver '%s'. This is valid only if "
            "that choice was made without the trait's statistics; otherwise the selection must be adjusted for."
            % (a.sender, a.receiver))
    Zg, n_drop = gene_table(gout, parse_regions(a.drop_regions))
    P, cnt = collapse(F, Zg, a.min_sep_mb)
    genes = sorted(set(P.ligand) | set(P.receptor))
    gi = {g: i for i, g in enumerate(genes)}
    iL = P.ligand.map(gi).to_numpy()
    iR = P.receptor.map(gi).to_numpy()
    z = Zg.z.reindex(genes).to_numpy()
    pg = np.clip(Zg.P.reindex(genes).to_numpy(float), 1e-320, 1.0)
    log("[pair] %s: family = %d pairs over %d genes (%s; classes %s). Excluded: %s; %d genes in dropped regions"
        % (a.trait, len(P), len(genes), src, "+".join(classes),
           ", ".join("%s=%d" % kv for kv in cnt.items()), n_drop))
    if len(P) < 10:
        die("family of %d pairs is too small to test" % len(P))
    rng = np.random.default_rng(a.seed)
    strata = degree_strata(iL, iR, len(genes), a.n_strata)
    res, conc = pairing_test(z, iL, iR, a.B, rng, strata)
    te = two_end_test(pg, iL, iR)
    deg = np.bincount(np.r_[iL, iR], minlength=len(genes))
    O = P.copy()
    O.insert(0, "trait", a.trait)
    O["z_L"], O["z_R"] = z[iL], z[iR]
    O["P_gene_L"], O["P_gene_R"] = pg[iL], pg[iR]
    for k in ("P_holm_L", "P_holm_R", "P_two_end", "P_iut"):
        O[k] = te[k]
    O["sig_two_end"] = O.P_two_end <= a.alpha
    for k in ("T_min", "P_perm_min", "P_maxT_min", "T_sum", "P_perm_sum", "P_maxT_sum"):
        O[k] = res[k]
    O["q_perm_min"] = bh(O.P_perm_min)
    O["degree_L"], O["degree_R"] = deg[iL], deg[iR]
    for side, col in (("L", "ligand"), ("R", "receptor")):
        O["chr_" + side] = Zg.chr.reindex(O[col]).to_numpy()
        O["mb_" + side] = np.round(Zg.mb.reindex(O[col]).to_numpy(), 3)
    O = O.sort_values(["P_two_end", "P_perm_min"]).reset_index(drop=True)
    write_tsv(O, os.path.join(out, "pair_test.tsv"))
    if "cells_L" in F.columns:
        sig = {frozenset(q) for q in zip(O.ligand[O.sig_two_end], O.receptor[O.sig_two_end])}
        Fc = F[[frozenset((x, y)) in sig for x, y in zip(F.ligand, F.receptor)]].copy()
        Fc.insert(0, "trait", a.trait)
        for c in ("det_L", "det_R"):
            Fc[c] = Fc[c].round(5)
        write_tsv(Fc.sort_values(["ligand", "receptor", "channel"]), os.path.join(out, "pair_channels.tsv"))
    C = pd.DataFrame(conc)
    C.insert(0, "trait", a.trait)
    C["n_pairs"], C["n_genes"], C["degree_strata"] = len(P), len(genes), a.n_strata
    write_tsv(C, os.path.join(out, "pairing_summary.tsv"))
    gt = pd.DataFrame(dict(gene=genes, z=z, P_gene=pg, P_holm=holm(pg), degree=deg))
    write_tsv(gt.sort_values("P_gene"), os.path.join(out, "family_genes.tsv"))
    n_sig = int(O.sig_two_end.sum())
    log("[pair] two-end test (Holm over %d family genes, alpha %.2g): %d pairs; pairing test: %d pairs with "
        "P_maxT_min <= %.2g; smallest q_perm_min %.3g"
        % (len(genes), a.alpha, n_sig, int((O.P_maxT_min <= a.alpha).sum()), a.alpha, O.q_perm_min.min()))
    log(C.to_string(index=False))
    log(O.head(10)[["ligand", "receptor", "pair_class", "z_L", "z_R", "P_two_end", "P_perm_min", "P_maxT_min",
                    "n_channels"]].to_string(index=False))
    close_run(out, rec, n_pairs=len(P), n_genes=len(genes), n_two_end=n_sig, exclusions=cnt)
