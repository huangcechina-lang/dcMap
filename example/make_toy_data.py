#!/usr/bin/env python3
"""Small synthetic dataset for run_example.sh: three sections (h5ad) and MAGMA-format gene statistics of two traits."""
import argparse
import os
import re

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.neighbors import NearestNeighbors

CTS = ["A", "B", "C", "D"]
CHRS = ["1", "2", "3", "6", "7", "8"]
PER_CHR = 200
RHO, BAND = 0.45, 4
N_CELLS, SIDE_UM = 3000, 1500.0
N_RECORDS, N_SIGNAL = 300, 30


def pick_pairs(resource, rng):
    R = pd.read_csv(resource, sep="\t", dtype=str, keep_default_na=False)
    first = R["mode"].str.lower().str.split(";").str[0]
    ok = first.isin(["secreted", "contact", "ecm"])
    sym = re.compile(r"^[A-Z][A-Z0-9]*$")
    ok &= R.ligand.map(lambda x: bool(sym.match(x))) & R.receptor.map(lambda x: bool(sym.match(x)))
    ok &= R.ligand != R.receptor
    R = R[ok].drop_duplicates(["ligand", "receptor"])
    return R.iloc[np.sort(rng.choice(len(R), N_RECORDS, replace=False))][["ligand", "receptor"]].to_numpy()


def gene_table(pairs, rng):
    lr = list(dict.fromkeys(pairs.ravel().tolist()))
    n = len(CHRS) * PER_CHR
    names = lr + ["BG%04d" % i for i in range(1, n - len(lr) + 1)]
    names = [names[i] for i in rng.permutation(n)]
    rows = []
    for c in CHRS:
        for j in range(PER_CHR):
            start = int(20e6 + j * 1e5)
            rows.append(dict(CHR=c, START=start, STOP=start + 20000 + 137 * (len(rows) % 50)))
    G = pd.DataFrame(rows)
    G["symbol"] = names
    G["id"] = [str(100001 + i) for i in range(n)]
    G["NSNPS"] = rng.integers(20, 400, n)
    G["NPARAM"] = np.maximum((G.NSNPS * rng.uniform(0.1, 0.4, n)).astype(int), 1)
    G["N"] = 100000 + rng.integers(0, 5000, n)
    G["MAC"] = rng.integers(2000, 40000, n)
    return G


def correlated_z(rng):
    R = np.eye(PER_CHR)
    for d in range(1, BAND + 1):
        R += np.diag(np.full(PER_CHR - d, RHO ** d), d) + np.diag(np.full(PER_CHR - d, RHO ** d), -d)
    w, V = np.linalg.eigh(R)
    A = V * np.sqrt(np.clip(w, 0, None))
    A /= np.sqrt((A ** 2).sum(1))[:, None]
    return np.concatenate([A @ rng.standard_normal(PER_CHR) for _ in CHRS])


def write_trait(out, trait, G, z):
    os.makedirs(os.path.join(out, "magma"), exist_ok=True)
    with open(os.path.join(out, "magma", trait + ".genes.raw"), "w") as fh:
        fh.write("# VERSION = 110\n# COVAR = NSAMP MAC\n")
        prev, j = None, 0
        for i, r in enumerate(G.itertuples()):
            j = 0 if r.CHR != prev else j + 1
            prev = r.CHR
            cor = " ".join("%.6f" % RHO ** d for d in range(min(BAND, j), 0, -1))
            fh.write("%s %s %d %d %d %d %d %d %.6f %s\n" % (r.id, r.CHR, r.START, r.STOP, r.NSNPS, r.NPARAM, r.N,
                                                            r.MAC, z[i], cor))
    for col, name in (("id", trait + ".genes.out"), ("symbol", trait + ".symbol.genes.out")):
        pd.DataFrame(dict(GENE=G[col], CHR=G.CHR, START=G.START, STOP=G.STOP, NSNPS=G.NSNPS, NPARAM=G.NPARAM,
                          N=G.N, ZSTAT=np.round(z, 6), P=stats.norm.sf(z))).to_csv(
            os.path.join(out, "magma", name), sep=" ", index=False)


def section(G, pairs, signal, rng):
    n = len(G)
    gi = {g: i for i, g in enumerate(G.symbol)}
    xy = rng.uniform(0, SIDE_UM, (N_CELLS, 2))
    left = 1.0 / (1.0 + np.exp((xy[:, 0] - SIDE_UM / 2) / 150.0))
    p = np.stack([0.15 + 0.2 * left, 0.15 + 0.2 * left, 0.35 - 0.2 * left, 0.35 - 0.2 * left], axis=1)
    ct = np.array([rng.choice(4, p=q) for q in p])
    mu = np.tile(section.base, (4, 1))
    mu[section.marker, np.arange(n)] *= section.fold
    for k, (a, b) in enumerate(pairs[signal]):
        mu[:, gi[a]] = 0.05
        mu[0, gi[a]] = section.level[k, 0]
        mu[:, gi[b]] = 0.05
        mu[1, gi[b]] = section.level[k, 1]
    lam = mu[ct] * rng.uniform(0.8, 1.25, N_CELLS)[:, None]
    X = rng.poisson(lam)
    A, B = np.where(ct == 0)[0], np.where(ct == 1)[0]
    near = NearestNeighbors(radius=40.0).fit(xy[A]).radius_neighbors(xy[B], return_distance=False)
    for a, b in pairs[signal]:
        hit = B[np.array([X[A[nb], gi[a]].any() for nb in near])]
        X[hit, gi[b]] = rng.poisson(4.0 * lam[hit, gi[b]])
    X = sparse.csr_matrix(X.astype(np.float32))
    obs = pd.DataFrame(dict(cell_type=pd.Categorical([CTS[c] for c in ct], categories=CTS)),
                       index=["cell%05d" % i for i in range(N_CELLS)])
    return ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=G.symbol.to_numpy()),
                      obsm=dict(spatial=xy.astype(np.float32)), uns=dict(spatial_unit="um"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lr", required=True, help="ligand-receptor resource")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    pairs = pick_pairs(a.lr, rng)
    G = gene_table(pairs, rng)
    used, signal = set(), []
    for k, (x, y) in enumerate(pairs):
        if len(signal) < N_SIGNAL and x not in used and y not in used:
            signal.append(k)
            used |= {x, y}
    signal = np.array(signal)
    n = len(G)
    section.base = rng.gamma(0.6, 0.5, n)
    section.marker = rng.integers(0, 4, n)
    section.fold = np.where(rng.random(n) < 0.5, rng.uniform(2, 8, n), 1.0)
    section.level = np.column_stack([rng.uniform(0.2, 0.6, len(signal)), rng.uniform(0.3, 1.0, len(signal))])
    os.makedirs(os.path.join(a.out, "h5ad"), exist_ok=True)
    for s in range(1, a.sections + 1):
        section(G, pairs, signal, rng).write_h5ad(os.path.join(a.out, "h5ad", "S%d.h5ad" % s))
    sig_genes = G.symbol.isin(set(pairs[signal].ravel())).to_numpy()
    z1 = correlated_z(rng) + 5.0 * sig_genes
    z2 = correlated_z(rng)
    with open(os.path.join(a.out, "traits.tsv"), "w") as fm, open(os.path.join(a.out, "genes_raw_map.tsv"), "w") as fr:
        fr.write("trait\traw\tsibling_out\tstatus\n")
        for trait, z in (("TRAIT1", z1), ("TRAIT2", z2)):
            write_trait(a.out, trait, G, z)
            fm.write("%s\tmagma/%s.symbol.genes.out\n" % (trait, trait))
            fr.write("%s\tmagma/%s.genes.raw\tmagma/%s.genes.out\tOK\n" % (trait, trait, trait))
    pd.DataFrame(pairs[signal], columns=["ligand", "receptor"]).to_csv(
        os.path.join(a.out, "planted_pairs.tsv"), sep="\t", index=False)
    print("wrote %s: %d sections of %d cells, %d genes, %d ligand-receptor pairs (%d planted on A->B and "
          "associated with TRAIT1)" % (a.out, a.sections, N_CELLS, n, len(pairs), len(signal)))


if __name__ == "__main__":
    main()
