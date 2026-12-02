"""Cell-type statistics per section and their merge. Uses no trait statistics.

  mean[t, g]   mean raw count of gene g in the cells of type t
  det[t, g]    fraction of the cells of type t with count > 0
  spec[t, g]   mean[t, g] / (mean over cell types of mean[., g] + eps), eps = 0.05 x median positive row mean
  ctscore      cell-type-mean channel score: for channel s->r each gene receives the sum over its pairs of
               mean[s, ligand] * mean[r, receptor], normalized across channels like spec
A cell type with fewer than --min_cells cells in a section is undefined in that section.
"""
import glob
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
from scipy import sparse as sp

from .common import close_run, die, log, open_run, write_tsv


def section_name(pkl):
    return re.sub(r"^inputs_|\.pkl$", "", os.path.basename(pkl))


def list_pkls(pkl_dir, gss_dir=""):
    """Sections = inputs_<s>.pkl; with gss_dir, only those that have a gss_spec_<s>.tsv there."""
    fs = sorted(glob.glob(os.path.join(pkl_dir, "inputs_*.pkl")))
    if gss_dir:
        have = {re.sub(r"^gss_spec_|\.tsv$", "", os.path.basename(f))
                for f in glob.glob(os.path.join(gss_dir, "gss_spec_*.tsv")) if "MEAN" not in os.path.basename(f)}
        missing = sorted(have - {section_name(f) for f in fs})
        if missing:
            die("sections with a GSS file but no pkl in %s: %s" % (pkl_dir, missing))
        fs = [f for f in fs if section_name(f) in have]
    if not fs:
        die("no inputs_*.pkl in %s%s" % (pkl_dir, " matching the GSS files of %s" % gss_dir if gss_dir else ""))
    return fs


class _Stub:
    """Stands in for the class of the pickled inputs when its module cannot be imported."""


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            if name == "CCGWASInputs" or "ccgwas" in module.lower():
                return _Stub
            raise


def load_section(pkl, legacy=""):
    """Read one inputs_<section>.pkl; only Y, cell_type, coord and gene_names are used."""
    for p in filter(None, (legacy or os.environ.get("DCMAP_LEGACY_PKG", "")).split(":")):
        if p not in sys.path:
            sys.path.insert(0, p)
    with open(pkl, "rb") as fh:
        d = _Unpickler(fh).load()
    if not isinstance(d, dict) or "inputs" not in d or "ct_categories" not in d:
        die("%s: expected a dict with 'inputs' and 'ct_categories'" % pkl)
    inp = d["inputs"]
    inp = inp.item() if isinstance(inp, np.ndarray) else inp
    cts = [str(c) for c in d["ct_categories"]]
    ct_raw = np.asarray(inp.cell_type)
    if np.issubdtype(ct_raw.dtype, np.number):
        ct = ct_raw.astype(int)
    else:
        lut = {c: i for i, c in enumerate(cts)}
        ct = np.array([lut.get(str(x), -1) for x in ct_raw])
    if ct.max() >= len(cts):
        die("%s: cell-type code %d but only %d names" % (pkl, ct.max(), len(cts)))
    Y = inp.Y
    if sp.issparse(Y):
        Y = Y.tocsr()
    else:
        Y = np.asarray(Y)
    if Y.shape[0] != len(ct):
        die("%s: %d cells in Y but %d labels" % (pkl, Y.shape[0], len(ct)))
    genes = np.array([str(g) for g in inp.gene_names])
    if len(set(genes)) != len(genes):
        die("%s: duplicated gene names" % pkl)
    lr = d.get("lr_df_full")
    if lr is None or not {"ligand_symbol", "receptor_symbol", "mode"} <= set(lr.columns):
        die("%s: lr_df_full with ligand_symbol, receptor_symbol, mode is required" % pkl)
    lr = lr[["ligand_symbol", "receptor_symbol", "mode"]].astype(str).drop_duplicates().reset_index(drop=True)
    return dict(Y=Y, ct=ct, cts=cts, genes=genes, lr=lr, coord=np.asarray(inp.coord, float))


def type_stats(Y, ct, T, min_cells):
    """Mean and detection rate per cell type; Y dense or sparse (cells x genes)."""
    G = Y.shape[1]
    M = np.full((T, G), np.nan)
    D = np.full((T, G), np.nan)
    n = np.zeros(T, int)
    sparse = sp.issparse(Y)
    for t in range(T):
        idx = np.where(ct == t)[0]
        n[t] = len(idx)
        if len(idx) < min_cells:
            continue
        if sparse:
            sub = Y[idx]
            M[t] = np.asarray(sub.sum(axis=0)).ravel() / len(idx)
            D[t] = np.asarray((sub > 0).sum(axis=0)).ravel() / len(idx)
        else:
            tot, pos = np.zeros(G), np.zeros(G)
            for lo in range(0, len(idx), 4096):
                blk = Y[idx[lo:lo + 4096]]
                tot += blk.sum(axis=0, dtype=np.float64)
                pos += (blk > 0).sum(axis=0)
            M[t], D[t] = tot / len(idx), pos / len(idx)
    return M, D, n


def spec_norm(A, eps_frac=0.05):
    """Rows = genes, columns = cell types or channels: A / (row mean over valid columns + eps)."""
    A = np.asarray(A, float)
    out = np.full_like(A, np.nan)
    ok = np.isfinite(A).all(axis=0) & (np.nan_to_num(A).sum(axis=0) > 0)
    if ok.sum() < 2:
        out[:, ok] = A[:, ok]
        return out
    ref = A[:, ok]
    rmean = ref.mean(axis=1)
    pos = rmean[rmean > 0]
    eps = eps_frac * float(np.median(pos)) if pos.size else 0.0
    out[:, ok] = ref / (rmean[:, None] + eps)
    return out


def ct_scores(M, L, R, T, eps_frac=0.05):
    """Gene x channel score from cell-type means; L, R = gene indices of the pairs; channel order s*T + r."""
    G = M.shape[1]
    A = np.zeros((G, T * T))
    valid = np.isfinite(M).all(axis=1)
    for s in range(T):
        for r in range(T):
            if not (valid[s] and valid[r]) or not len(L):
                A[:, s * T + r] = np.nan
                continue
            w = M[s, L] * M[r, R]
            np.add.at(A[:, s * T + r], L, w)
            np.add.at(A[:, s * T + r], R, w)
    return spec_norm(A, eps_frac)


def pair_index(lr, genes, mode, allowed=None):
    """Gene indices (L, R) of the pairs of `mode` (None = every mode, each pair once), restricted to `allowed`."""
    gi = {g: i for i, g in enumerate(genes)}
    d = lr[lr["mode"] == mode] if mode else lr.drop_duplicates(["ligand_symbol", "receptor_symbol"])
    L, R = [], []
    for a, b in zip(d.ligand_symbol, d.receptor_symbol):
        if a in gi and b in gi and (allowed is None or (a, b) in allowed):
            L.append(gi[a])
            R.append(gi[b])
    return np.array(L, int), np.array(R, int)


def run_section(a):
    """One section -> <out_dir>/per_section/<section>.npz."""
    from .resource import load_clean
    P = load_section(a.pkl, a.legacy)
    smp = section_name(a.pkl)
    T = len(P["cts"])
    M, D, n = type_stats(P["Y"], P["ct"], T, a.min_cells)
    spec = spec_norm(M.T, a.eps_frac).T
    Lf, Rf = pair_index(P["lr"], P["genes"], a.mode)
    clean = load_clean(a.resource_clean)
    allowed = set(zip(clean.ligand, clean.receptor))
    Lc, Rc = pair_index(P["lr"], P["genes"], None, allowed)
    out = os.path.join(a.out_dir, "per_section")
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "%s.tmp%d.npz" % (smp, os.getpid()))
    np.savez_compressed(tmp, genes=P["genes"], cts=np.array(P["cts"]), ncell=n,
                        mean=M.astype(np.float32), det=D.astype(np.float32), spec=spec.astype(np.float32),
                        ct_full=ct_scores(M, Lf, Rf, T, a.eps_frac).astype(np.float32),
                        ct_clean=ct_scores(M, Lc, Rc, T, a.eps_frac).astype(np.float32),
                        lr=P["lr"].to_numpy(str), mode=a.mode, n_pairs=np.array([len(Lf), len(Lc)]))
    os.replace(tmp, os.path.join(out, smp + ".npz"))
    log("[node] %s: %d cells, %d genes, cells per type %s; pairs by mode in the pkl %s; pairs used: full (%s) "
        "%d / clean %d" % (smp, P["Y"].shape[0], len(P["genes"]), ",".join(map(str, n)),
                           P["lr"]["mode"].value_counts().to_dict(), a.mode, len(Lf), len(Lc)))
    if not len(Lf):
        die("%s: the pkl has no pair of mode '%s'" % (a.pkl, a.mode))


def merge(a):
    """All per-section files of a tissue -> merged tables in <out_dir>."""
    fs = sorted(glob.glob(os.path.join(a.out_dir, "per_section", "*.npz")))
    want = [section_name(f) for f in list_pkls(a.pkl_dir, a.gss_dir)]
    have = [os.path.basename(f)[:-4] for f in fs]
    if sorted(want) != sorted(have):
        die("per-section files do not match the section set: missing %s, extra %s"
            % (sorted(set(want) - set(have)), sorted(set(have) - set(want))))
    Z = [np.load(f, allow_pickle=False) for f in fs]
    cts = [str(x) for x in Z[0]["cts"]]
    for f, z in zip(fs, Z):
        if [str(x) for x in z["cts"]] != cts:
            die("%s: cell-type vocabulary differs from the first section" % f)
    T = len(cts)
    genes = sorted(set().union(*[set(map(str, z["genes"])) for z in Z]))
    gi = {g: i for i, g in enumerate(genes)}
    S, G = len(Z), len(genes)
    mean = np.full((S, T, G), np.nan, np.float32)
    det = np.full((S, T, G), np.nan, np.float32)
    spec = np.full((S, T, G), np.nan, np.float32)
    ctf = np.zeros((S, G, T * T), np.float32)
    ctc = np.zeros((S, G, T * T), np.float32)
    ncell = np.zeros((S, T), int)
    for k, z in enumerate(Z):
        ix = np.array([gi[str(g)] for g in z["genes"]])
        mean[k][:, ix] = z["mean"]
        det[k][:, ix] = z["det"]
        spec[k][:, ix] = z["spec"]
        ctf[k][ix] = np.nan_to_num(z["ct_full"], nan=0.0)
        ctc[k][ix] = np.nan_to_num(z["ct_clean"], nan=0.0)
        ncell[k] = z["ncell"]
    codes = [str(t) for t in range(T)]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m_mean, m_det, m_spec = np.nanmean(mean, 0), np.nanmean(det, 0), np.nanmean(spec, 0)
    rec = open_run(os.path.join(a.out_dir, "merged"), "nodes_merge",
                   dict(sections=sorted(have), min_cells=a.min_cells, mode=a.mode), fs)
    out = os.path.join(a.out_dir, "merged")

    def tab(M, pre):
        d = pd.DataFrame(M.T, index=genes, columns=["%s_%s" % (pre, c) for c in codes])
        d.index.name = "gene"
        return d

    write_tsv(tab(m_mean, "mean"), os.path.join(out, "node_mean.tsv"), index=True)
    write_tsv(tab(m_det, "det"), os.path.join(out, "node_det.tsv"), index=True)
    write_tsv(tab(np.nan_to_num(m_spec, nan=0.0), "spec"), os.path.join(out, "node_spec.tsv"), index=True)
    cols = ["%d->%d:%s" % (s, r, a.mode) for s in range(T) for r in range(T)]
    for nm, arr in (("full", ctf), ("clean", ctc)):
        d = pd.DataFrame(arr.mean(0), index=genes, columns=cols)
        d.index.name = "gene"
        write_tsv(d, os.path.join(out, "ctscore_%s.tsv" % nm), index=True)
    write_tsv(pd.DataFrame(dict(code=codes, name=cts)), os.path.join(out, "celltypes.tsv"))
    nc = pd.DataFrame(ncell, index=have, columns=["n_%s" % c for c in codes])
    nc.index.name = "section"
    write_tsv(nc, os.path.join(out, "n_cells.tsv"), index=True)
    lr = pd.DataFrame(np.concatenate([z["lr"] for z in Z]), columns=["ligand", "receptor", "mode"]).drop_duplicates()
    write_tsv(lr.sort_values(["ligand", "receptor", "mode"]), os.path.join(out, "lr_pairs_in_data.tsv"))
    np.savez_compressed(os.path.join(out, "det_by_section.npz"), det=det, ncell=ncell, genes=np.array(genes),
                        sections=np.array(have), cts=np.array(cts))
    log("[node] merged %d sections: %d genes, %d cell types (%s) -> %s"
        % (S, G, T, ", ".join("%s=%s" % (c, n) for c, n in zip(codes, cts)), out))
    close_run(out, rec, n_genes=G, n_sections=S)


def units(a):
    """Coordinate-unit check per section: span, median nearest-neighbour distance and implied cell density."""
    from scipy.spatial import cKDTree
    rows = []
    for f in list_pkls(a.pkl_dir, getattr(a, "gss_dir", "")):
        P = load_section(f, a.legacy)
        xy = P["coord"][:, :2]
        rng = np.random.default_rng(0)
        idx = rng.choice(len(xy), min(len(xy), 50000), replace=False)
        d = cKDTree(xy).query(xy[idx], k=2)[0][:, 1]
        span = xy.max(0) - xy.min(0)
        area = float(max(span[0] * span[1], 1e-9))
        rows.append(dict(section=section_name(f), n_cells=len(xy), span_x=float(span[0]), span_y=float(span[1]),
                         nn_median=float(np.median(d)), nn_q10=float(np.quantile(d, 0.1)),
                         nn_q90=float(np.quantile(d, 0.9)),
                         cells_per_mm2_if_um=len(xy) / area * 1e6,
                         cells_per_mm2_if_half_um=len(xy) / area * 4e6))
    D = pd.DataFrame(rows)
    med_nn, max_span = float(D.nn_median.median()), float(D[["span_x", "span_y"]].max().max())
    if med_nn >= 18:
        verdict = "nearest-neighbour distance suggests 0.5 um (DNB) units: um_per_unit = 0.5 (confirm with the GEF)"
    elif med_nn <= 15:
        verdict = "nearest-neighbour distance suggests micrometres: um_per_unit = 1 (confirm with the GEF)"
    else:
        verdict = "UNDETERMINED from coordinates alone: check the GEF resolution attribute"
    log(D.to_string(index=False, float_format=lambda v: "%.1f" % v))
    log("\nmedian nearest-neighbour distance %.1f units; largest span %.0f units -> %s" % (med_nn, max_span, verdict))
    if getattr(a, "out", ""):
        write_tsv(D, a.out)
        open(a.out + ".verdict.txt", "w").write(verdict + "\n")
    return D, verdict
