#!/usr/bin/env python3
"""Select the ligand-receptor pairs of the analysis and set the coordinate unit of one inputs_<section>.pkl.

  python prep_pkl.py --src inputs_X.pkl --out_dir <new directory> --classified lr_pairs_classified.tsv
                     --classes secreted_curated,secreted_omnipath,contact,ecm [--factor F]

Pairs of the given classes (table written by `python -m dcmap resource`; gene symbols, no self pairs) are kept and
labelled 'paracrine', so that all of them are analysed at one radius of 80 coordinate units. Coordinates are
multiplied by --factor: 2 turns micrometres into units of 0.5 um, so that the radius is 40 um. The source file
is not changed.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd


def die(msg):
    sys.exit("prep_pkl.py: " + msg)


def load(path):
    with open(path, "rb") as fh:
        d = pickle.load(fh)
    if not isinstance(d, dict) or "inputs" not in d:
        die("%s: expected the dict written by prepare_inputs.py" % path)
    return d, d["inputs"]


def allowed_pairs(path, classes):
    P = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    need = {"ligand", "receptor", "pair_class", "symbol_ok", "self_pair"}
    if not need <= set(P.columns):
        die("%s lacks columns %s" % (path, sorted(need - set(P.columns))))
    have = set(P.pair_class)
    miss = [c for c in classes if c not in have]
    if miss:
        die("class(es) %s not in %s (it has: %s)" % (miss, path, sorted(have)))
    ok = P.pair_class.isin(set(classes)) & P.symbol_ok.str.lower().eq("true") & ~P.self_pair.str.lower().eq("true")
    P = P[ok]
    return {(a, b): c for a, b, c in zip(P.ligand, P.receptor, P.pair_class)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--classified", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--factor", type=float, default=1.0)
    ap.add_argument("--unit", default="", help="unit recorded after scaling (default: half_um for a factor other than 1)")
    ap.add_argument("--code", default="", help="directory with ccgwas_v4core.py")
    a = ap.parse_args()
    if a.code:
        sys.path.insert(0, a.code)
    if not np.isfinite(a.factor) or a.factor <= 0:
        die("--factor must be positive")
    src = os.path.realpath(a.src)
    dst = os.path.realpath(a.out_dir)
    if os.path.dirname(src) == dst:
        die("--out_dir must not be the directory of --src")
    name = os.path.basename(src)
    out = os.path.join(dst, name)
    if os.path.exists(out):
        die("%s exists already" % out)
    classes = [c for c in a.classes.split(",") if c]
    cls = allowed_pairs(a.classified, classes)
    d, inp = load(src)

    lp = inp.LR_pairs
    if not isinstance(lp, pd.DataFrame) or not {"ligand_idx", "receptor_idx", "mode"} <= set(lp.columns):
        die("%s: inputs.LR_pairs is not the table with ligand_idx, receptor_idx, mode" % name)
    genes = np.asarray(inp.gene_names).astype(str)
    li = lp["ligand_idx"].to_numpy(np.int64)
    ri = lp["receptor_idx"].to_numpy(np.int64)
    if len(li) and (li.min() < 0 or ri.min() < 0 or li.max() >= len(genes) or ri.max() >= len(genes)):
        die("%s: a gene index of the ligand-receptor table is outside gene_names" % name)
    L, R = genes[li], genes[ri]
    full = d.get("lr_df_full")
    has_full = isinstance(full, pd.DataFrame)
    if has_full:
        if len(full) != len(lp) or not {"ligand_idx", "receptor_idx", "mode"} <= set(full.columns):
            die("%s: lr_df_full and inputs.LR_pairs do not have the same rows" % name)
        if not (np.array_equal(full["ligand_idx"].to_numpy(np.int64), li)
                and np.array_equal(full["receptor_idx"].to_numpy(np.int64), ri)):
            die("%s: lr_df_full and inputs.LR_pairs list different gene pairs" % name)
        if {"ligand_symbol", "receptor_symbol"} <= set(full.columns):
            if not (np.array_equal(full["ligand_symbol"].astype(str).to_numpy(), L)
                    and np.array_equal(full["receptor_symbol"].astype(str).to_numpy(), R)):
                die("%s: the symbols of lr_df_full do not match gene_names at its indices" % name)
    before = {str(k): int(v) for k, v in lp["mode"].astype(str).value_counts().items()}
    in_cls = np.array([(x, y) in cls for x, y in zip(L, R)], bool)
    keep = np.zeros(len(li), bool)
    seen = set()
    for k in np.where(in_cls)[0]:
        key = (int(li[k]), int(ri[k]))
        if key not in seen:
            seen.add(key)
            keep[k] = True
    n_dup = int(in_cls.sum() - keep.sum())
    if not keep.any():
        die("%s: no pair of the classes %s is in the table" % (name, classes))
    by_class = {}
    for x, y in zip(L[keep], R[keep]):
        by_class[cls[(x, y)]] = by_class.get(cls[(x, y)], 0) + 1
    new_lp = lp.loc[keep].copy()
    new_lp["mode"] = "paracrine"
    new_lp = new_lp.reset_index(drop=True)
    inp.LR_pairs = new_lp[["ligand_idx", "receptor_idx", "mode"]] if list(lp.columns) == ["ligand_idx", "receptor_idx", "mode"] else new_lp
    if has_full:
        nf = full.loc[keep].copy()
        nf["mode"] = "paracrine"
        d["lr_df_full"] = nf.reset_index(drop=True)
    exp_pairs = list(zip(li[keep].tolist(), ri[keep].tolist()))

    c0 = np.asarray(inp.coord, np.float64)
    if a.factor != 1.0:
        inp.coord = (c0 * a.factor).astype(np.float32)
        d["coord_scale_applied"] = float(a.factor) * float(d.get("coord_scale_applied", 1.0))
        d["coord_unit"] = a.unit or "half_um"
    exp_coord = np.asarray(inp.coord)
    md5 = hashlib.md5(open(a.classified, "rb").read()).hexdigest()
    info = dict(source=src, classes=classes, resource_table=os.path.abspath(a.classified), resource_md5=md5,
                rows_before=int(len(li)), modes_before=before, rows_kept=int(keep.sum()), kept_by_class=by_class,
                rows_other_class_or_unknown=int((~in_cls).sum()), duplicate_gene_pairs_dropped=n_dup,
                factor=float(a.factor))
    d["lr_relabel"] = info

    os.makedirs(dst, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dst, suffix=".tmp")
    with os.fdopen(fd, "wb") as fh:
        pickle.dump(d, fh, protocol=4)
    d2, inp2 = load(tmp)
    lp2 = inp2.LR_pairs
    ok = (np.array_equal(np.asarray(inp2.coord), exp_coord)
          and np.array_equal(np.asarray(inp2.cell_type), np.asarray(inp.cell_type))
          and list(np.asarray(inp2.gene_names)) == list(np.asarray(inp.gene_names))
          and tuple(inp2.Y.shape) == tuple(inp.Y.shape)
          and list(zip(lp2["ligand_idx"].astype(int).tolist(), lp2["receptor_idx"].astype(int).tolist())) == exp_pairs
          and set(lp2["mode"].astype(str)) == {"paracrine"})
    if has_full:
        f2 = d2["lr_df_full"]
        ok = ok and len(f2) == len(lp2) and set(f2["mode"].astype(str)) == {"paracrine"} \
            and f2["ligand_idx"].astype(int).tolist() == lp2["ligand_idx"].astype(int).tolist() \
            and f2["receptor_idx"].astype(int).tolist() == lp2["receptor_idx"].astype(int).tolist()
    if not ok:
        os.remove(tmp)
        die("%s: the check of the written file failed; nothing was written for it" % name)
    os.replace(tmp, out)
    with open(os.path.join(dst, name[:-4] + ".relabel.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print("  %-26s x%g  pairs %d -> %d (%s); other classes or unknown %d; duplicates %d; modes before: %s"
          % (name, a.factor, len(li), int(keep.sum()), ", ".join("%s %d" % kv for kv in sorted(by_class.items())),
             int((~in_cls).sum()), n_dup, ", ".join("%s %d" % kv for kv in sorted(before.items()))), flush=True)


if __name__ == "__main__":
    main()
