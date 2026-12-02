"""Gene-level annotation table for the channel test: channel scores, node specificity, ligand/receptor roles."""
import os

import numpy as np
import pandas as pd

from .common import die, log, parse_channel
from .resource import load_clean


def read_matrix(path, mode="paracrine"):
    """genes x channels table (gss_spec_MEAN.tsv or ctscore_*.tsv); returns DataFrame with columns 's->r'."""
    d = pd.read_csv(path, sep="\t")
    d = d.rename(columns={d.columns[0]: "gene"})
    d["gene"] = d.gene.astype(str)
    if d.gene.duplicated().any():
        die("%s: duplicated genes" % path)
    d = d.set_index("gene")
    keep, names = [], []
    for c in d.columns:
        pc = parse_channel(c)
        if pc is None:
            continue
        s, r, md = pc
        if md and md != mode:
            continue
        keep.append(c)
        names.append("%s->%s" % (s, r))
    if not keep:
        die("%s: no channel columns of mode '%s'" % (path, mode))
    if len(set(names)) != len(names):
        die("%s: duplicated channels after dropping the mode suffix" % path)
    out = d[keep].astype(float)
    out.columns = names
    if not np.isfinite(out.to_numpy()).all():
        die("%s: non-finite scores" % path)
    return out


def roles(nodes_dir, mode="paracrine", resource_clean="", clean=False):
    """(ligand set, receptor set, pairs) of the pairs present in the data: the pairs of `mode`, or with clean=True the
    secreted classes of the resource."""
    lr = pd.read_csv(os.path.join(nodes_dir, "lr_pairs_in_data.tsv"), sep="\t", dtype=str, keep_default_na=False)
    if clean:
        if not resource_clean:
            die("clean roles need --resource_clean")
        ok = load_clean(resource_clean)
        allowed = set(zip(ok.ligand, ok.receptor))
        lr = lr[[(a, b) in allowed for a, b in zip(lr.ligand, lr.receptor)]].drop_duplicates(["ligand", "receptor"])
    else:
        lr = lr[lr["mode"] == mode]
    if not len(lr):
        die("no ligand-receptor pair left in %s (mode %s, clean %s)" % (nodes_dir, mode, clean))
    return set(lr.ligand), set(lr.receptor), lr


def level_columns(nodes_dir, index, isL, isR):
    """Percentile rank of a gene's mean expression over cell types, alone and times the two role indicators."""
    f = os.path.join(nodes_dir, "node_mean.tsv")
    if not os.path.exists(f):
        die("model M1x needs %s (rerun `nodes`)" % f)
    M = pd.read_csv(f, sep="\t", index_col=0)
    M.index = M.index.astype(str)
    m = np.nanmean(np.where(np.isfinite(M.to_numpy(float)), M.to_numpy(float), np.nan), axis=1)
    lvl = pd.Series(np.nan_to_num(m, nan=0.0), index=M.index).reindex(index).fillna(0.0)
    lvl = lvl.rank(method="average") / len(lvl)
    return pd.DataFrame({"lvl": lvl.to_numpy(), "Llvl": lvl.to_numpy() * np.asarray(isL, float),
                         "Rlvl": lvl.to_numpy() * np.asarray(isR, float)}, index=index)


def low_detection_genes(nodes_dir, min_det):
    """Ligand and receptor genes detected in less than `min_det` of the cells of every cell type."""
    if not min_det or min_det <= 0:
        return set()
    f = os.path.join(nodes_dir, "node_det.tsv")
    if not os.path.exists(f):
        die("--min_det needs %s (rerun `nodes`)" % f)
    D = pd.read_csv(f, sep="\t", index_col=0)
    lr = pd.read_csv(os.path.join(nodes_dir, "lr_pairs_in_data.tsv"), sep="\t", dtype=str, keep_default_na=False)
    genes = set(lr.ligand) | set(lr.receptor)
    mx = D.max(axis=1)
    return set(mx.index[mx.to_numpy() < min_det].astype(str)) & genes


def annotation_table(score_file, nodes_dir, mode="paracrine", resource_clean="", clean_roles=False,
                     ct_score_file=""):
    """One row per gene: channel scores (x:), cell-type-mean scores (ct:), specificity (spec_), role indicators (isL,
    isR), their products, detect_breadth and gss_total."""
    spec = pd.read_csv(os.path.join(nodes_dir, "node_spec.tsv"), sep="\t", index_col=0)
    spec.index = spec.index.astype(str)
    X = spec.copy()
    types = [c[len("spec_"):] for c in spec.columns]
    S = read_matrix(score_file, mode)
    extra = sorted(set(S.index) - set(X.index))
    if extra:
        log("  [annot] %d genes of the score file are not in the node table and are ignored (first: %s)"
            % (len(extra), extra[:3]))
    S = S.reindex(X.index).fillna(0.0)
    for c in S.columns:
        s, r = c.split("->")
        if s not in types or r not in types:
            die("channel %s refers to a cell-type code missing from the node table (%s)" % (c, types))
    lig, rec, _ = roles(nodes_dir, mode, resource_clean, clean_roles)
    X["isL"] = X.index.isin(lig).astype(float)
    X["isR"] = X.index.isin(rec).astype(float)
    for t in types:
        X["Lspec_%s" % t] = X.isL * X["spec_%s" % t]
        X["Rspec_%s" % t] = X.isR * X["spec_%s" % t]
    Sv = S.to_numpy()
    X["detect_breadth"] = (Sv > 0).sum(axis=1).astype(float)
    X["gss_total"] = np.log1p(Sv.sum(axis=1))
    if os.path.exists(os.path.join(nodes_dir, "node_mean.tsv")):
        X = pd.concat([X, level_columns(nodes_dir, X.index, X.isL, X.isR)], axis=1)
    X = pd.concat([X, S.add_prefix("x:")], axis=1)
    if ct_score_file:
        C = read_matrix(ct_score_file, mode).reindex(X.index).fillna(0.0)
        miss = [c for c in S.columns if c not in C.columns]
        if miss:
            die("cell-type-mean scores lack channels %s" % miss[:5])
        X = pd.concat([X, C[S.columns].add_prefix("ct:")], axis=1)
    return X, types, list(S.columns)


def gss_mean(a):
    """Mean of the per-section channel scores; a gene or channel missing from a section counts as 0."""
    import glob
    from .common import close_run, open_run, write_tsv
    fs = [f for f in sorted(glob.glob(os.path.join(a.gss_dir, "gss_spec_*.tsv")))
          if "MEAN" not in os.path.basename(f)]
    if not fs:
        die("no gss_spec_*.tsv in %s" % a.gss_dir)
    out_dir = os.path.dirname(os.path.abspath(a.out))
    if os.path.realpath(out_dir) == os.path.realpath(a.gss_dir):
        die("--out must not be inside --gss_dir")
    rec = open_run(out_dir, "gss-mean", dict(gss_dir=os.path.abspath(a.gss_dir), mode=a.mode,
                                             sections=[os.path.basename(f) for f in fs]), fs)
    acc = None
    for f in fs:
        d = read_matrix(f, a.mode)
        acc = d if acc is None else acc.add(d, fill_value=0.0)
    acc = (acc / len(fs)).fillna(0.0)
    acc.columns = ["%s:%s" % (c, a.mode) for c in acc.columns]
    acc.index.name = "gene"
    write_tsv(acc, a.out, index=True)
    log("[gss-mean] %d sections -> %d genes x %d channels: %s" % (len(fs), acc.shape[0], acc.shape[1], a.out))
    close_run(out_dir, rec, n_sections=len(fs))
