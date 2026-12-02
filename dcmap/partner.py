"""Partner-shuffle test on the cell-type-mean channel score.

The receptor column of the pair list is permuted K times: every gene keeps its role, its number of partners and
its expression. Per channel, the t statistic of the channel test is compared with that of the shuffled lists:
P_partner = (1 + #{t_shuffle >= t_obs}) / (K + 1).
"""
import os

import numpy as np
import pandas as pd

from . import magma_io as mio
from .channel_test import Fitter, Trait, build_designs
from .common import bh, close_run, die, log, open_run, parse_regions, write_tsv
from .resource import load_clean
from .scores import level_columns, low_detection_genes
from .sections import ct_scores


def score_table(M, genes, L, R, T, eps_frac=0.05):
    A = np.nan_to_num(ct_scores(M, L, R, T, eps_frac), nan=0.0)
    return pd.DataFrame(A, index=genes, columns=["x:%d->%d" % (s, r) for s in range(T) for r in range(T)])


def build_X(base, S):
    X = pd.concat([base, S], axis=1)
    Sv = S.to_numpy()
    X["detect_breadth"] = (Sv > 0).sum(axis=1).astype(float)
    X["gss_total"] = np.log1p(Sv.sum(axis=1))
    return X


def setup(nodes_dir, mode="paracrine", clean=True, resource_clean=""):
    """Merged cell-type means, the pair list and the trait-free annotation columns."""
    Mn = pd.read_csv(os.path.join(nodes_dir, "node_mean.tsv"), sep="\t", index_col=0)
    Mn.index = Mn.index.astype(str)
    spec = pd.read_csv(os.path.join(nodes_dir, "node_spec.tsv"), sep="\t", index_col=0)
    spec.index = spec.index.astype(str)
    genes = list(Mn.index)
    if list(spec.index) != genes:
        die("node_mean.tsv and node_spec.tsv have different genes")
    types = [c[len("spec_"):] for c in spec.columns]
    M = Mn.to_numpy(float).T
    defined = np.isfinite(M).any(axis=1)
    if not defined.all():
        log("  [partner] cell types never defined (fewer than min_cells in every section), channels skipped: %s"
            % [types[t] for t in np.where(~defined)[0]])
    M = np.nan_to_num(M, nan=0.0)
    lr = pd.read_csv(os.path.join(nodes_dir, "lr_pairs_in_data.tsv"), sep="\t", dtype=str, keep_default_na=False)
    if clean:
        if not resource_clean:
            die("the cleaned pair set needs --resource_clean")
        ok = load_clean(resource_clean)
        allowed = set(zip(ok.ligand, ok.receptor))
        lr = lr[[(x, y) in allowed for x, y in zip(lr.ligand, lr.receptor)]]
    else:
        lr = lr[lr["mode"] == mode]
    gi = {g: i for i, g in enumerate(genes)}
    lr = lr[lr.ligand.isin(gi) & lr.receptor.isin(gi)].drop_duplicates(["ligand", "receptor"])
    L = lr.ligand.map(gi).to_numpy()
    R = lr.receptor.map(gi).to_numpy()
    if len(L) < 50:
        die("only %d pairs: too few to shuffle" % len(L))
    base = spec.copy()
    base["isL"] = base.index.isin(set(lr.ligand)).astype(float)
    base["isR"] = base.index.isin(set(lr.receptor)).astype(float)
    for t in types:
        base["Lspec_%s" % t] = base.isL * base["spec_%s" % t]
        base["Rspec_%s" % t] = base.isR * base["spec_%s" % t]
    base = pd.concat([base, level_columns(nodes_dir, base.index, base.isL, base.isR)], axis=1)
    return dict(M=M, genes=genes, types=types, defined=defined, L=L, R=R, base=base)


class Shuffler:
    """Channel-test designs for the true or a shuffled pair list (same trait, same genes)."""

    def __init__(self, S, tr, channels, names, models, ridge_delta=0.1, transform="trunc5", trait=""):
        self.S, self.tr, self.channels, self.names, self.models = S, tr, channels, names, models
        self.ridge_delta, self.transform, self.trait = ridge_delta, transform, trait
        self.shared, self.shared_base = {}, {}

    def designs(self, L, R):
        S = self.S
        X = build_X(S["base"], score_table(S["M"], S["genes"], L, R, len(S["types"])))
        fit = Fitter(self.tr, X, self.ridge_delta, False, self.transform)
        fit._col.update(self.shared)
        fit._base.update(self.shared_base)
        designs, meta = build_designs(fit, self.trait, S["types"], self.channels, self.names, self.models, False,
                                      swap=True)
        if not self.shared:
            varying = ("detect_breadth", "gss_total")
            self.shared.update({k: v for k, v in fit._col.items() if not k.startswith("x:") and k not in varying})
            self.shared_base.update({k: v for k, v in fit._base.items() if not set(k) & set(varying)})
        return fit, designs, meta


def run(a):
    files = mio.trait_files(a.trait, a.manifest, a.raw_map, a.raw_dir, a.data_root)
    out = os.path.join(a.out_dir, a.trait)
    models = a.models.split(",")
    params = dict(trait=a.trait, nodes=os.path.abspath(a.nodes_dir), K=a.K, models=models, seed=a.seed,
                  full_resource=a.full_resource, ridge_delta=a.ridge_delta, drop_regions=a.drop_regions, mode=a.mode,
                  min_det=a.min_det,
                  transform=a.transform, homotypic=a.homotypic)
    rec = open_run(out, "partner", params, [files["raw"], os.path.join(a.nodes_dir, "node_mean.tsv")])
    S = setup(a.nodes_dir, a.mode, not a.full_resource, a.resource_clean)
    types, L, R, T = S["types"], S["L"], S["R"], len(S["types"])
    ct = pd.read_csv(os.path.join(a.nodes_dir, "celltypes.tsv"), sep="\t", dtype=str, keep_default_na=False)
    names = dict(zip(ct.code, ct.name))
    tr = Trait(files["raw"], files["sibling_out"], files["sym_out"], S["base"].index,
               drop_regions=parse_regions(a.drop_regions), drop_genes=low_detection_genes(a.nodes_dir, a.min_det))
    if a.min_det > 0:
        log("[partner] --min_det %g: %d ligand/receptor genes left out" % (a.min_det, tr.n_drop_genes))
    channels = ["%s->%s" % (types[s], types[r]) for s in range(T) for r in range(T)
                if (a.homotypic or s != r) and S["defined"][s] and S["defined"][r]]
    sh = Shuffler(S, tr, channels, names, models, a.ridge_delta, a.transform, a.trait)

    def tvals(Lx, Rx):
        fit, designs, meta = sh.designs(Lx, Rx)
        return {k: fit.fit(D)["t"] for k, D in designs.items()}, meta

    obs, meta = tvals(L, R)
    rng = np.random.default_rng(a.seed)
    acc = {k: [] for k in obs}
    log("[partner] %s: %d genes, %d pairs (%d ligands, %d receptors), %d channels, %d shuffles"
        % (a.trait, tr.n, len(L), len(set(L)), len(set(R)), len(channels), a.K))
    for i in range(a.K):
        tv, _ = tvals(L, rng.permutation(R))
        for k in acc:
            acc[k].append(tv.get(k, np.nan))
        if (i + 1) % 100 == 0:
            log("  shuffle %d / %d" % (i + 1, a.K))
    rows = []
    for k, t in obs.items():
        v = np.asarray(acc[k], float)
        v = v[np.isfinite(v)]
        row = dict(meta[k])
        row.update(t_obs=t, shuffle_mean=float(v.mean()), shuffle_sd=float(v.std(ddof=1)),
                   z_partner=float((t - v.mean()) / v.std(ddof=1)), n_shuffle=len(v),
                   P_partner=(1 + int((v >= t).sum())) / (len(v) + 1.0))
        rows.append(row)
    O = pd.DataFrame(rows)
    O["q_partner"] = O.groupby("model")["P_partner"].transform(lambda v: bh(v.to_numpy()))
    O = O.sort_values(["model", "P_partner", "z_partner"], ascending=[True, True, False])
    write_tsv(O, os.path.join(out, "partner_shuffle.tsv"))
    log(O.groupby("model").head(6)[["unit", "sender", "receiver", "model", "t_obs", "shuffle_mean", "z_partner",
                                    "P_partner", "q_partner"]].to_string(index=False))
    close_run(out, rec, n_pairs=len(L), n_genes=tr.n)
