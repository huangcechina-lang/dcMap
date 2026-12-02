"""MAGMA files: .genes.out, .genes.raw, the gene ID to symbol map and gene-level covariates.

.genes.raw (MAGMA v1.10), one line per gene after the '#' header lines:
    GENE CHR START STOP NSNPS NPARAM N MAC ZSTAT  r_1 ... r_k
The k trailing values are the correlations with the k genes that precede the gene in the file.
"""
import os

import numpy as np
import pandas as pd

from .common import MHC_GRCH37, die, log, zscore

RAW_COLS = ["GENE", "CHR", "START", "STOP", "NSNPS", "NPARAM", "N", "MAC", "ZSTAT"]


def read_genes_out(path):
    d = pd.read_csv(path, sep=r"\s+", comment="#")
    d.columns = [c.upper() for c in d.columns]
    need = {"GENE", "CHR", "START", "STOP", "ZSTAT"}
    if not need <= set(d.columns):
        die("%s: missing columns %s" % (path, sorted(need - set(d.columns))))
    if "NSNPS" not in d.columns and "NSNP" in d.columns:
        d = d.rename(columns={"NSNP": "NSNPS"})
    d["GENE"] = d.GENE.astype(str)
    d["CHR"] = d.CHR.astype(str)
    for c in ("START", "STOP", "NSNPS", "NPARAM", "N", "ZSTAT", "P"):
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    n0 = len(d)
    d = d.drop_duplicates("GENE", keep="first")
    if len(d) != n0:
        log("  [genes.out] %s: %d duplicated gene IDs dropped (first kept)" % (os.path.basename(path), n0 - len(d)))
    return d.reset_index(drop=True)


def parse_genes_raw(path):
    """Return (fixed, cors): fixed = DataFrame in file order, cors = list of float arrays (one per gene)."""
    fixed, cors = [], []
    with open(path) as fh:
        for ln in fh:
            if ln.startswith("#"):
                continue
            t = ln.split()
            if len(t) < 9:
                continue
            fixed.append(t[:9])
            cors.append(np.array(t[9:], dtype=float) if len(t) > 9 else np.zeros(0))
    if not fixed:
        die("%s: no gene lines" % path)
    F = pd.DataFrame(fixed, columns=RAW_COLS)
    F["GENE"] = F.GENE.astype(str)
    F["CHR"] = F.CHR.astype(str)
    for c in RAW_COLS[2:]:
        F[c] = pd.to_numeric(F[c], errors="coerce")
    chrs = F.CHR.to_numpy()
    change = np.r_[True, chrs[1:] != chrs[:-1]]
    if len(pd.unique(chrs)) != int(change.sum()):
        die("%s: chromosomes are not contiguous in the file; the correlation layout cannot be read" % path)
    start_of = np.maximum.accumulate(np.where(change, np.arange(len(F)), 0))
    within = np.arange(len(F)) - start_of
    nc = np.array([len(c) for c in cors])
    bad = np.where(nc > within)[0]
    if len(bad):
        die("%s: gene %s lists %d correlations but has only %d predecessors on its chromosome"
            % (path, F.GENE[bad[0]], nc[bad[0]], within[bad[0]]))
    if F.GENE.duplicated().any():
        die("%s: duplicated gene IDs" % path)
    return F, cors


def build_id_map(raw_sibling_out, symbol_out, tol_frac=0.98):
    """Gene ID -> symbol from two .genes.out files of the same MAGMA run (one keyed by ID, one by symbol), matched by
    row order and checked by position and ZSTAT."""
    A = read_genes_out(raw_sibling_out)
    B = read_genes_out(symbol_out)
    if len(A) != len(B):
        M = A[["CHR", "START", "STOP", "GENE"]].merge(B[["CHR", "START", "STOP", "GENE"]],
                                                      on=["CHR", "START", "STOP"], suffixes=("_raw", "_sym"))
        frac = len(M) / max(1, min(len(A), len(B)))
        if frac < tol_frac:
            return None, "row counts differ and position match covers only %.1f%%" % (100 * frac)
        if M.GENE_raw.duplicated().any():
            M = M.drop_duplicates("GENE_raw")
        return dict(zip(M.GENE_raw, M.GENE_sym)), "matched by position: %d (%.1f%%)" % (len(M), 100 * frac)
    same = ((A.CHR.values == B.CHR.values) & (A.START.values == B.START.values) & (A.STOP.values == B.STOP.values))
    frac = float(same.mean())
    if frac < tol_frac:
        return None, "row order mismatch (positions agree %.1f%%)" % (100 * frac)
    za, zb = A.ZSTAT.to_numpy(float), B.ZSTAT.to_numpy(float)
    m = np.isfinite(za) & np.isfinite(zb)
    if m.sum() and not np.allclose(za[m], zb[m], atol=1e-4):
        r = float(np.corrcoef(za[m], zb[m])[0, 1])
        if r < 0.999:
            return None, "ZSTAT disagree (r=%.4f): the two files are from different runs" % r
    return dict(zip(A.GENE, B.GENE)), "row order, positions agree %.1f%%" % (100 * frac)


def read_manifest(path):
    """trait label -> symbol .genes.out (two tab-separated columns; '#' lines ignored)."""
    out = {}
    for ln in open(path):
        if not ln.strip() or ln.startswith("#"):
            continue
        f = ln.rstrip("\n").split("\t")
        if len(f) >= 2 and f[0].strip():
            out[f[0].strip()] = f[1].strip()
    return out


def resolve(path, root):
    """Relative paths of the manifest and the map are taken from the data root."""
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.join(root, path)


def trait_files(trait, manifest, raw_map, raw_dir, root):
    """Return dict(sym_out, raw, sibling_out) for a trait or die with the reason."""
    man = read_manifest(manifest)
    if trait not in man:
        die("trait '%s' is not in %s (known: %s ...)" % (trait, manifest, ", ".join(sorted(man)[:8])))
    R = pd.read_csv(raw_map, sep="\t", dtype=str, keep_default_na=False).fillna("")
    r = R[R.trait == trait]
    if not len(r) or (("status" in r.columns) and r.status.iloc[0] != "OK"):
        die("trait '%s' has no usable .genes.raw in %s" % (trait, raw_map))
    raw = os.path.join(raw_dir, "%s.genes.raw" % trait)
    if not os.path.exists(raw):
        raw = resolve(r.raw.iloc[0], root)
    sib = resolve(r.sibling_out.iloc[0], root) if "sibling_out" in r.columns else ""
    sym = resolve(man[trait], root)
    for nm, p in (("symbol .genes.out", sym), (".genes.raw", raw), ("sibling .genes.out", sib)):
        if not p or not os.path.exists(p):
            die("trait '%s': %s not found (%s)" % (trait, nm, p))
    return dict(sym_out=sym, raw=raw, sibling_out=sib)


def in_regions(chr_, mb, regions):
    hit = np.zeros(len(chr_), bool)
    for c, lo, hi in regions:
        hit |= (np.asarray(chr_).astype(str) == str(c)) & (mb >= lo) & (mb <= hi)
    return hit


def residualized_z(G, drop_regions=(MHC_GRCH37,), covars="log"):
    """ZSTAT residualized on log gene length and log variant count and standardized, over the genes outside the dropped
    regions."""
    d = G.dropna(subset=["ZSTAT", "START", "STOP", "NSNPS"]).copy()
    d["mb"] = (d.START + d.STOP) / 2e6
    hit = in_regions(d.CHR.to_numpy(), d.mb.to_numpy(), drop_regions)
    d = d[~hit]
    glen = np.maximum((d.STOP - d.START).abs().to_numpy(float), 1.0)
    ns = np.maximum(d.NSNPS.to_numpy(float), 1.0)
    X = [np.ones(len(d)), zscore(np.log(glen)), zscore(np.log(ns))]
    if covars == "log+raw":
        X += [zscore(glen), zscore(ns)]
    X = np.column_stack(X)
    z0 = d.ZSTAT.to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, z0, rcond=None)
    out = pd.DataFrame(dict(z_raw=z0, z=zscore(z0 - X @ beta), chr=d.CHR.to_numpy(), mb=d.mb.to_numpy()),
                       index=d.GENE.to_numpy())
    out["P"] = d.P.to_numpy(float) if "P" in d.columns else np.nan
    out.index.name = "gene"
    return out, int(hit.sum())


def internal_covariates(F, size_def="nsnps"):
    """Gene-level covariates of MAGMA's gene-level regression: gene size, gene density, inverse mean MAC, their logs,
    and sample size where it varies."""
    nsnp = F.NSNPS.to_numpy(float)
    npar = F.NPARAM.to_numpy(float)
    N = F.N.to_numpy(float)
    mac = F.MAC.to_numpy(float)
    bp = (F.STOP - F.START).abs().to_numpy(float)
    size = {"nsnps": nsnp, "nparam": npar, "bp": bp}[size_def]
    dens = npar / np.maximum(nsnp, 1)
    cols = {}
    for nm, v in (("size", size), ("density", dens), ("N", N), ("invmac", 1.0 / np.maximum(mac, 1e-9))):
        v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
        if np.all(np.isnan(v)):
            continue
        v = np.where(np.isnan(v), np.nanmedian(v), v)
        if v.std() > 1e-12 * max(abs(v.mean()), 1.0):
            cols[nm] = v
            cols["log_" + nm] = np.log(v)
    return cols


def truncate_z(z, lo_sd=3.0, hi_sd=6.0):
    """MAGMA's outlier rule for the gene statistic (bounds at lo_sd and hi_sd standard deviations)."""
    z = np.asarray(z, float)
    sd = z.std(axis=0)
    return np.minimum(np.maximum(z, -lo_sd * sd), z.mean(axis=0) + hi_sd * sd)
