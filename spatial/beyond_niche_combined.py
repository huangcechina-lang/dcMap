#!/usr/bin/env python3
"""Beyond-niche axis: ligand-receptor pair weights against permutations of cells within cell-type x niche blocks.

  draw    One fixed set of control gene pairs per channel (default 20,000), used in every section. Control genes
          come from the ligand and receptor pools of the resource (genes present in the MAGMA file, with positive
          channel specificity in >= 1 section); known pairs in either orientation are excluded. Genes are binned
          by ligand detection in the sender type, receptor detection in the receiver type, the share of sections
          with positive specificity and the cross detections; half of the draws copy the bins of a known pair
          (--match_frac), half are uniform over the detection bins.
  score   Per section, for annotated and control pairs on the same linked cell pairs and the same permutations:
          the weight W, its permutation mean and SD, S = (W - mean) / SD and the permutation P.
          --exclude_contact_um: receivers with a sender-type cell within this distance are left out.
          Sections can be scored in separate calls (--samples).

Outputs (prefix --out):  .controls.tsv  .draw.json  .det/  .score/<section>.tsv, .json
niche_perm_fisher.py combines the per-section permutation P values.
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import re
import sys
import time
import zlib

import numpy as np
import pandas as pd
from scipy import sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import celltypes

TAB = "\t"
CHUNK = 128
SD_REL_FLOOR = 1e-9
RADIUS = {"juxtacrine": 15.0, "paracrine": 80.0, "secreted": 200.0}


def load_z(path):
    g = pd.read_csv(path, sep=r"\s+")
    g.columns = [c.upper() for c in g.columns]
    ns = "NSNPS" if "NSNPS" in g.columns else "NSNP"
    glen = (np.abs(pd.to_numeric(g["STOP"], errors="coerce")
                   - pd.to_numeric(g["START"], errors="coerce"))
            if "STOP" in g.columns and "START" in g.columns
            else pd.to_numeric(g[ns], errors="coerce") * 1000.0)
    out = pd.DataFrame({"z": pd.to_numeric(g["ZSTAT"], errors="coerce").values,
                        "nsnps": pd.to_numeric(g[ns], errors="coerce").values,
                        "glen": np.asarray(glen, float)},
                       index=g["GENE"].astype(str))
    return out[~out.index.duplicated()].dropna()


def crc(s):
    return zlib.crc32(str(s).encode()) & 0xFFFFFFFF


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve_channels(a):
    CT = celltypes.resolve(a.ct_names, celltypes.codes_from_gss(a.gss_dir, a.mode))
    if not CT:
        sys.exit("no gss_spec_*.tsv with %s channels in %s" % (a.mode, a.gss_dir))
    if a.channels:
        inv = {v: k for k, v in CT.items()}
        fwd = []
        for c in a.channels.split(","):
            c = c.strip()
            if not c:
                continue
            if "->" not in c:
                sys.exit("channel '%s': expected sender->receiver" % c)
            s_, r_ = [inv.get(x.strip(), x.strip()) for x in c.split("->")]
            if s_ not in CT or r_ not in CT:
                sys.exit("channel '%s': unknown cell type; known %s" % (c, CT))
            if s_ != r_:
                fwd.append("%s->%s:%s" % (s_, r_, a.mode))
        fwd = sorted(set(fwd))
    elif a.hub:
        H = celltypes.hub_code(a.hub, CT)
        fwd = ["%s->%s:%s" % (x, H, a.mode) for x in sorted(CT) if x != H]
    else:
        sys.exit("give --hub or --channels")
    if not fwd:
        sys.exit("no channel to test")
    return CT, fwd


def chan_codes(c):
    s, r = c.split(":")[0].split("->")
    return int(s), int(r)


def list_sections(a):
    out = []
    for gf in sorted(glob.glob(os.path.join(a.gss_dir, "gss_spec_*.tsv"))):
        smp = re.sub(r"^gss_spec_|\.tsv$", "", os.path.basename(gf))
        pkl = os.path.join(a.pkl_dir, "inputs_%s.pkl" % smp)
        if not os.path.exists(pkl):
            print("  [%s] no pkl, skipped" % smp)
            continue
        out.append((smp, gf, pkl))
    if getattr(a, "samples", ""):
        want = [x.strip() for x in a.samples.split(",") if x.strip()]
        have = {s for s, _, _ in out}
        miss = [w for w in want if w not in have]
        if miss:
            sys.exit("--samples not found (need gss_spec_<s>.tsv and inputs_<s>.pkl): %s" % miss)
        out = [x for x in out if x[0] in set(want)]
    if not out:
        sys.exit("no section with both GSS and pkl")
    return out


def load_section(pkl, vocab):
    with open(pkl, "rb") as f:
        d = pickle.load(f)
    inp = d["inputs"]
    inp = inp.item() if isinstance(inp, np.ndarray) else inp
    cts = [str(x) for x in d["ct_categories"]]
    vocab = celltypes.same_vocab(cts, vocab, pkl)
    ct_raw = np.asarray(inp.cell_type)
    ct = (ct_raw.astype(int) if np.issubdtype(ct_raw.dtype, np.number)
          else np.array([cts.index(str(x)) for x in ct_raw]))
    Y = inp.Y
    Y = Y.tocsr() if sp.issparse(Y) else np.asarray(Y)
    genes = [str(g) for g in inp.gene_names]
    return dict(ct=ct, coord=np.asarray(inp.coord, np.float32), Y=Y, genes=genes,
                gi={g: i for i, g in enumerate(genes)}, cts=cts, lr=d["lr_df_full"]), vocab


def det_block(Y, rows, cols):
    if not len(rows) or not len(cols):
        return np.zeros(len(cols))
    if sp.issparse(Y):
        M = Y[rows][:, cols]
        return np.asarray((M > 0).sum(axis=0), float).ravel() / len(rows)
    return (np.asarray(Y)[np.ix_(rows, cols)] > 0).mean(axis=0)


def dense_block(Y, rows, cols):
    if sp.issparse(Y):
        return Y[rows][:, cols].toarray().astype(np.float32)
    return np.asarray(np.asarray(Y)[np.ix_(rows, cols)], np.float32)


def read_gss(gf):
    G = pd.read_csv(gf, sep=TAB)
    G = G.rename(columns={G.columns[0]: "gene"}).set_index("gene")
    G.index = G.index.astype(str)
    if G.index.duplicated().any():
        print("  !! %s: %d duplicated gene rows; the first is used"
              % (os.path.basename(gf), int(G.index.duplicated().sum())))
        G = G[~G.index.duplicated()]
    return G


def atomic_write_tsv(df, path):
    tmp = path + ".tmp%d" % os.getpid()
    df.to_csv(tmp, sep=TAB, index=False)
    os.replace(tmp, path)


def atomic_write_text(txt, path):
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        f.write(txt)
    os.replace(tmp, path)


def section_detection(smp, pkl, mode, cache_dir, vocab):
    """Per-type detection of the ligand and receptor genes of the mode; cached per section."""
    cache = os.path.join(cache_dir, smp + ".npz")
    st = os.stat(pkl)
    key = "v2:%d:%d:%s" % (st.st_size, st.st_mtime_ns, mode)
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if str(z["key"]) == key:
            cts = [str(x) for x in z["cts"]]
            vocab = celltypes.same_vocab(cts, vocab, pkl)
            return {k: z[k] for k in z.files}, vocab
    S, vocab = load_section(pkl, vocab)
    lr = S["lr"]
    lm = lr[lr["mode"] == mode]
    lig = sorted({str(x) for x in lm["ligand_symbol"] if str(x) in S["gi"]})
    rec = sorted({str(x) for x in lm["receptor_symbol"] if str(x) in S["gi"]})
    pool = sorted(set(lig) | set(rec))
    cols = [S["gi"][g] for g in pool]
    nt = len(S["cts"])
    det = np.zeros((nt, len(pool)), np.float32)
    ncell = np.zeros(nt, np.int64)
    for t in range(nt):
        rows = np.where(S["ct"] == t)[0]
        ncell[t] = len(rows)
        if len(rows):
            det[t] = det_block(S["Y"], rows, cols)
    out = dict(key=np.array(key), cts=np.array(S["cts"], dtype=str), pool=np.array(pool, dtype=str),
               lig=np.array(lig, dtype=str), rec=np.array(rec, dtype=str), det=det, ncell=ncell,
               realL=np.array([str(x) for x in lr["ligand_symbol"]], dtype=str),
               realR=np.array([str(x) for x in lr["receptor_symbol"]], dtype=str),
               modeL=np.array([str(x) for x in lm["ligand_symbol"]], dtype=str),
               modeR=np.array([str(x) for x in lm["receptor_symbol"]], dtype=str))
    tmp = cache + ".tmp%d.npz" % os.getpid()
    np.savez(tmp, **out)
    os.replace(tmp, cache)
    return out, vocab


def quantile_bins(v, n_bin):
    """Equal-count bins by average rank, so that tied values share a bin."""
    v = np.asarray(v, float)
    if not len(v):
        return np.zeros(0, int)
    r = pd.Series(v).rank(method="average").to_numpy()
    return np.clip(np.floor((r - 0.5) / len(v) * n_bin).astype(int), 0, n_bin - 1)


def zero_or_tertile(v):
    """0 for exactly zero (never detected), else 1 + tertile among the positive values."""
    v = np.asarray(v, float)
    out = np.zeros(len(v), int)
    pos = v > 0
    if pos.any():
        out[pos] = 1 + quantile_bins(v[pos], 3)
    return out


def cmd_draw(a):
    CT, fwd = resolve_channels(a)
    secs = list_sections(a)
    zgenes = set(load_z(a.genes_out).index)
    cdir = a.out + ".det"
    os.makedirs(cdir, exist_ok=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    info, vocab = {}, None
    t0 = time.time()
    for i, (smp, _, pkl) in enumerate(secs, 1):
        info[smp], vocab = section_detection(smp, pkl, a.mode, cdir, vocab)
        print("  [%2d/%d] %-14s detection of %d genes  %.0fs"
              % (i, len(secs), smp, len(info[smp]["pool"]), time.time() - t0), flush=True)
    real = set()
    for x in info.values():
        real |= set(zip(x["realL"].tolist(), x["realR"].tolist()))
    excl = real | {(r, l) for l, r in real}
    real_mode = set()
    for x in info.values():
        real_mode |= set(zip(x["modeL"].tolist(), x["modeR"].tolist()))
    nzsets = {c: [] for c in fwd}
    for smp, gf, _ in secs:
        hdr = list(pd.read_csv(gf, sep=TAB, nrows=0).columns)
        cols = [c for c in fwd if c in hdr]
        if not cols:
            continue
        G = pd.read_csv(gf, sep=TAB, usecols=[hdr[0]] + cols)
        G = G.rename(columns={hdr[0]: "gene"})
        G["gene"] = G["gene"].astype(str)
        G = G.drop_duplicates("gene").set_index("gene")
        for c in cols:
            nzsets[c].append(set(G.index[G[c].to_numpy(float) > 0]) & zgenes)

    rows, rep = [], []
    for c in fwd:
        sc, rc = chan_codes(c)
        accL, nL, accR, nR, accLx, nLx, accRx, nRx = {}, {}, {}, {}, {}, {}, {}, {}
        for x in info.values():
            ls, rs = set(x["lig"].tolist()), set(x["rec"].tolist())
            if x["ncell"][sc] > 0:
                for g, dv in zip(x["pool"].tolist(), x["det"][sc]):
                    if g in ls:
                        accL[g] = accL.get(g, 0.0) + float(dv)
                        nL[g] = nL.get(g, 0) + 1
                    if g in rs:
                        accRx[g] = accRx.get(g, 0.0) + float(dv)
                        nRx[g] = nRx.get(g, 0) + 1
            if x["ncell"][rc] > 0:
                for g, dv in zip(x["pool"].tolist(), x["det"][rc]):
                    if g in rs:
                        accR[g] = accR.get(g, 0.0) + float(dv)
                        nR[g] = nR.get(g, 0) + 1
                    if g in ls:
                        accLx[g] = accLx.get(g, 0.0) + float(dv)
                        nLx[g] = nLx.get(g, 0) + 1
        ns_c = len(nzsets[c])
        if not ns_c:
            sys.exit("%s: no GSS file has this channel" % c)
        fcount = {}
        for z_ in nzsets[c]:
            for g in z_:
                fcount[g] = fcount.get(g, 0) + 1
        sL = {g: accL[g] / nL[g] for g in sorted(accL) if g in zgenes and accL[g] > 0 and fcount.get(g, 0) > 0}
        sR = {g: accR[g] / nR[g] for g in sorted(accR) if g in zgenes and accR[g] > 0 and fcount.get(g, 0) > 0}
        if len(sL) < 2 or len(sR) < 2:
            sys.exit("%s: too few candidate ligands (%d) or receptors (%d) for controls" % (c, len(sL), len(sR)))
        fam = sorted({(L, R) for z_ in nzsets[c] for L, R in real_mode if L in z_ and R in z_})
        gL, gR = list(sL), list(sR)
        dL = dict(zip(gL, quantile_bins([sL[g] for g in gL], a.n_bin)))
        dR = dict(zip(gR, quantile_bins([sR[g] for g in gR], a.n_bin)))
        xL_ = {g: accLx[g] / nLx[g] if nLx.get(g) else 0.0 for g in gL}
        xR_ = {g: accRx[g] / nRx[g] if nRx.get(g) else 0.0 for g in gR}
        xbL = dict(zip(gL, zero_or_tertile([xL_[g] for g in gL])))
        xbR = dict(zip(gR, zero_or_tertile([xR_[g] for g in gR])))
        fb = lambda g: int(np.ceil(4.0 * fcount.get(g, 0) / ns_c))
        cellL, cellR, cellLx, cellRx = {}, {}, {}, {}
        for g in gL:
            cellL.setdefault((dL[g], fb(g)), []).append(g)
            cellLx.setdefault((dL[g], fb(g), xbL[g]), []).append(g)
        for g in gR:
            cellR.setdefault((dR[g], fb(g)), []).append(g)
            cellRx.setdefault((dR[g], fb(g), xbR[g]), []).append(g)
        byDL, byDR = {}, {}
        for g in gL:
            byDL.setdefault(dL[g], []).append(g)
        for g in gR:
            byDR.setdefault(dR[g], []).append(g)
        kL, kR = sorted(byDL), sorted(byDR)
        tgt = [(L, R) for L, R in fam if L in dL and R in dR]

        def pick(cells3, cells, byd, key, rng):
            cand = cells3.get(key) or cells.get(key[:2]) or byd.get(key[0])
            return cand[rng.integers(len(cand))] if cand else None
        rng = np.random.default_rng([a.seed, crc(c)])
        seen, picks, tries = set(), [], 0
        while len(picks) < a.n_ctrl and tries < 50 * a.n_ctrl:
            tries += 1
            if tgt and rng.random() < a.match_frac:
                L0, R0 = tgt[rng.integers(len(tgt))]
                L = pick(cellLx, cellL, byDL, (dL[L0], fb(L0), xbL[L0]), rng)
                R = pick(cellRx, cellR, byDR, (dR[R0], fb(R0), xbR[R0]), rng)
                how = "real_cells"
            else:
                b1, b2 = kL[rng.integers(len(kL))], kR[rng.integers(len(kR))]
                L = byDL[b1][rng.integers(len(byDL[b1]))]
                R = byDR[b2][rng.integers(len(byDR[b2]))]
                how = "uniform"
            if L is None or R is None or L == R or (L, R) in excl or (L, R) in seen:
                continue
            seen.add((L, R))
            picks.append((L, R, how))
        for k, (L, R, how) in enumerate(picks):
            rows.append(dict(channel=c, ctrl_id="%s|c%06d" % (c, k), ligand=L, receptor=R,
                             detL_mean=sL[L], detR_mean=sR[R], binL=dL[L], binR=dR[R],
                             detLr_mean=xL_[L], detRs_mean=xR_[R], xbinL=xbL[L], xbinR=xbR[R],
                             fL=fcount.get(L, 0), fR=fcount.get(R, 0), draw=how))
        rep.append(dict(channel=c, sender=CT.get(str(sc), sc), receiver=CT.get(str(rc), rc),
                        n_ligand_pool=len(gL), n_receptor_pool=len(gR), n_family_pairs=len(fam),
                        n_drawn=len(picks)))
        print("  %-18s %s->%s  candidates: %d ligands, %d receptors (positive specificity in >= 1 of %d sections); "
              "%d family pairs; %d controls" % (c, CT.get(str(sc), sc), CT.get(str(rc), rc), len(gL), len(gR),
                                                ns_c, len(fam), len(picks)))
        if len(picks) < a.n_ctrl:
            print("    !! only %d of %d controls could be drawn" % (len(picks), a.n_ctrl))
    atomic_write_tsv(pd.DataFrame(rows), a.out + ".controls.tsv")
    meta = dict(n_ctrl=a.n_ctrl, n_bin=a.n_bin, match_frac=a.match_frac, seed=a.seed, mode=a.mode, channels=fwd,
                sections=[s for s, _, _ in secs], genes_out=os.path.abspath(a.genes_out),
                n_known_pairs_excluded=len(real), report=rep)
    atomic_write_text(json.dumps(meta, indent=1), a.out + ".draw.json")
    print("wrote %s.controls.tsv (%d rows)" % (a.out, len(rows)))


def cell_pairs(coord, ct, sc, rc, radius, max_pairs, rng, r_keep=None):
    """Sender-receiver cell pairs within the radius, subsampled to max_pairs. None if a cell type is absent; r_keep
    (bool over cells) restricts the receivers before the subsample."""
    from sklearn.neighbors import NearestNeighbors
    si = np.where(ct == sc)[0]
    ri = np.where(ct == rc)[0]
    if not len(si) or not len(ri):
        return None
    if r_keep is not None:
        ri = ri[r_keep[ri]]
        if not len(ri):
            return np.array([], int), np.array([], int)
    nb = NearestNeighbors(radius=radius).fit(coord[ri]).radius_neighbors(coord[si], return_distance=False)
    S_, R_ = [], []
    for x, nbx in enumerate(nb):
        if len(nbx):
            S_.append(np.full(len(nbx), si[x]))
            R_.append(ri[nbx])
    S_ = np.concatenate(S_) if S_ else np.array([], int)
    R_ = np.concatenate(R_) if R_ else np.array([], int)
    if sc == rc and len(S_):
        k = S_ != R_
        S_, R_ = S_[k], R_[k]
    if max_pairs and len(S_) > max_pairs:
        s2 = rng.choice(len(S_), max_pairs, replace=False)
        S_, R_ = S_[s2], R_[s2]
    return S_, R_


def s_stat(EL, ER, li, rj, Sloc, Rloc, PSloc, PRloc):
    """W, S, permutation P, permutation mean and SD for pairs (columns li of EL, rj of ER)."""
    n_perm = PSloc.shape[0]
    n = len(li)
    w = np.empty(n)
    S = np.full(n, np.nan)
    p = np.full(n, np.nan)
    pm = np.full(n, np.nan)
    ps = np.full(n, np.nan)
    for st in range(0, n, CHUNK):
        sl = slice(st, st + CHUNK)
        A = EL[:, li[sl]]
        B = ER[:, rj[sl]]
        w_ = (A[Sloc] * B[Rloc]).mean(axis=0, dtype=np.float64)
        acc = np.empty((n_perm, A.shape[1]))
        for b in range(n_perm):
            acc[b] = (A[PSloc[b]] * B[PRloc[b]]).mean(axis=0, dtype=np.float64)
        m, s = acc.mean(axis=0), acc.std(axis=0)
        ok = s > SD_REL_FLOOR * np.maximum(np.abs(m), 1e-300)
        w[sl] = w_
        S[sl] = np.where(ok, (w_ - m) / np.where(ok, s, 1.0), np.nan)
        p[sl] = (1 + (acc >= w_[None, :]).sum(axis=0)) / (1 + n_perm)
        pm[sl], ps[sl] = m, s
    return w, S, p, pm, ps


def w_positive(EL, ER, li, rj, Sl, Rl):
    """For pairs (column li of EL, column rj of ER): any cell pair (Sl, Rl) with both genes detected."""
    out = np.zeros(len(li), bool)
    if not len(li) or not len(Sl):
        return out
    li, rj = np.asarray(li), np.asarray(rj)
    BL, BR = EL > 0, ER > 0
    step = max(1, min(256, int(4e7 // max(len(Sl), 1))))
    for st in range(0, len(li), step):
        sl = slice(st, st + step)
        out[sl] = (BL[:, li[sl]][Sl] & BR[:, rj[sl]][Rl]).any(axis=0)
    return out


def score_config(a, fwd, controls_md5):
    return dict(version="6.2", seed=a.seed, n_perm_e=a.n_perm_e, K_niche=a.K_niche, k_spatial=a.k_spatial,
                max_cell_pairs=a.max_cell_pairs, mode=a.mode, radius=RADIUS[a.mode],
                gss_max_pairs=a.gss_max_pairs, gss_seed=a.gss_seed, control_filter=a.control_filter,
                exclude_contact_um=a.exclude_contact_um, um_per_unit=a.um_per_unit,
                controls_md5=controls_md5, genes_out=os.path.abspath(a.genes_out),
                gss_dir=os.path.abspath(a.gss_dir), pkl_dir=os.path.abspath(a.pkl_dir), channels=fwd)


def block_perms(blocks, N, n_perm, rng, cells):
    """n_perm within-block permutations of all cells; returns the permuted index of `cells` (n_perm x len)."""
    out = np.empty((n_perm, len(cells)), np.int64)
    for b in range(n_perm):
        perm = np.arange(N)
        for idx in blocks:
            if len(idx) > 1:
                perm[idx] = rng.permutation(idx)
        out[b] = perm[cells]
    return out


def contact_perms(block, ct, rc, keep, pairs, n_perm, rng):
    """Within-block permutations for the contact exclusion: excluded receivers form blocks of their own. Returns
    (permuted senders, permuted receivers), n_perm x n_pairs."""
    bc = block.astype(np.int64).copy()
    bc[(ct == rc) & ~keep] += int(block.max()) + 1
    blocks_c = [np.where(bc == b)[0] for b in np.unique(bc)]
    both = np.concatenate([pairs[0], pairs[1]])
    P_ = block_perms(blocks_c, len(ct), n_perm, rng, both)
    return P_[:, :len(pairs[0])], P_[:, len(pairs[0]):]


def cmd_score(a):
    sys.path.insert(0, a.code)
    from niches import build_niches
    from channel_gss import directed_pairs
    CT, fwd = resolve_channels(a)
    cf = a.out + ".controls.tsv"
    if not os.path.exists(cf):
        sys.exit("%s missing: run draw first" % cf)
    ctrl = pd.read_csv(cf, sep=TAB, dtype={"ligand": str, "receptor": str})
    miss = [c for c in fwd if c not in set(ctrl.channel)]
    if miss:
        sys.exit("no controls for %s in %s: rerun draw with the same --hub/--channels" % (miss, cf))
    cfg = score_config(a, fwd, md5(cf))
    zdf = load_z(a.genes_out)
    secs = list_sections(a)
    odir = a.out + ".score"
    os.makedirs(odir, exist_ok=True)
    vocab = None
    t_all = time.time()
    for fi, (smp, gf, pkl) in enumerate(secs, 1):
        fo, fj = os.path.join(odir, smp + ".tsv"), os.path.join(odir, smp + ".json")
        if os.path.exists(fo) and os.path.exists(fj) and not a.force:
            if json.load(open(fj)).get("config") == cfg:
                print("  [%2d/%d] %-14s done before, skipped" % (fi, len(secs), smp))
                continue
        t0 = time.time()
        G = read_gss(gf)
        cols = [c for c in G.columns if str(c).endswith(a.mode)]
        need = [c for c in fwd if c in cols]
        if not need:
            print("  [%2d/%d] %-14s no tested channel in the GSS file" % (fi, len(secs), smp))
            continue
        u = [g for g in G.index if g in zdf.index]
        u_set = set(u)
        Wu = G.loc[u, need].to_numpy(float)
        S, vocab = load_section(pkl, vocab)
        ct, coord, Y, gi = S["ct"], S["coord"], S["Y"], S["gi"]
        ct_str = ct.astype(str)
        N = len(ct)
        niche = build_niches(coord, ct, len(S["cts"]), k_spatial=a.k_spatial, K=a.K_niche, seed=a.seed)
        block = ct.astype(np.int64) * (a.K_niche + 1) + niche.astype(np.int64)
        blocks = [np.where(block == b)[0] for b in np.unique(block)]
        lm = S["lr"][S["lr"]["mode"] == a.mode]
        lr_pairs = list(dict.fromkeys(zip(lm["ligand_symbol"].astype(str), lm["receptor_symbol"].astype(str))))

        cp, rkeep = {}, {}
        contact = a.exclude_contact_um > 0
        for c in need:
            sc, rc = chan_codes(c)
            keep = None
            if contact:
                from sklearn.neighbors import NearestNeighbors
                si_, ri_ = np.where(ct == sc)[0], np.where(ct == rc)[0]
                keep = np.zeros(N, bool)
                if len(si_) and len(ri_):
                    dist, _ = NearestNeighbors(n_neighbors=1).fit(coord[si_]).kneighbors(coord[ri_])
                    keep[ri_] = dist[:, 0] > a.exclude_contact_um / a.um_per_unit
                rkeep[c] = keep
            pr = cell_pairs(coord, ct, sc, rc, RADIUS[a.mode], a.max_cell_pairs,
                            np.random.default_rng([a.seed, crc(smp), crc(c)]), r_keep=keep)
            if pr is not None:
                cp[c] = pr
        if not cp:
            print("  [%2d/%d] %-14s no tested channel has both cell types" % (fi, len(secs), smp))
            continue
        PS = {c: np.empty((a.n_perm_e, len(cp[c][0])), np.int64) for c in cp}
        PR = {c: np.empty((a.n_perm_e, len(cp[c][0])), np.int64) for c in cp}
        if not contact:
            rng_p = np.random.default_rng([a.seed, crc(smp), 1])
            for b in range(a.n_perm_e):
                perm = np.arange(N)
                for idx in blocks:
                    if len(idx) > 1:
                        perm[idx] = rng_p.permutation(idx)
                for c in cp:
                    PS[c][b] = perm[cp[c][0]]
                    PR[c][b] = perm[cp[c][1]]
        else:
            for c in cp:
                _, rc = chan_codes(c)
                PS[c], PR[c] = contact_perms(block, ct, rc, rkeep[c], cp[c], a.n_perm_e,
                                             np.random.default_rng([a.seed, crc(smp), crc(c), 1]))

        recs = []
        for j, c in enumerate(need):
            if c not in cp:
                continue
            sc, rc = chan_codes(c)
            nz = {u[i] for i in np.where(Wu[:, j] > 0)[0]}
            fam = [("real", "", L, R) for L, R in lr_pairs
                   if L in nz and R in nz and L in gi and R in gi]
            cc = ctrl[ctrl.channel == c]
            cand = [(i, L, R) for i, L, R in zip(cc.ctrl_id, cc.ligand, cc.receptor)
                    if L in u_set and R in u_set and L in gi and R in gi]
            si = np.where(ct == sc)[0]
            ri = np.where(ct == rc)[0]
            posS = np.full(N, -1, np.int64)
            posS[si] = np.arange(len(si))
            posR = np.full(N, -1, np.int64)
            posR[ri] = np.arange(len(ri))
            Lg = sorted({x[2] for x in fam} | {x[1] for x in cand})
            Rg = sorted({x[3] for x in fam} | {x[2] for x in cand})
            if not Lg or not Rg:
                continue
            EL = dense_block(Y, si, [gi[g] for g in Lg])
            ER = dense_block(Y, ri, [gi[g] for g in Rg])
            Lp = {g: k for k, g in enumerate(Lg)}
            Rp = {g: k for k, g in enumerate(Rg)}
            Sg, Rg_ = directed_pairs(coord, ct_str, str(sc), str(rc), RADIUS[a.mode], a.gss_max_pairs, a.gss_seed)
            Sgl, Rgl = posS[Sg], posR[Rg_]
            wpos_f = w_positive(EL, ER, [Lp[x[2]] for x in fam], [Rp[x[3]] for x in fam], Sgl, Rgl)
            wpos_c = w_positive(EL, ER, [Lp[x[1]] for x in cand], [Rp[x[2]] for x in cand], Sgl, Rgl)
            gl = np.array([x[1] in nz for x in cand], bool)
            gr = np.array([x[2] in nz for x in cand], bool)
            keep = (gl | wpos_c) & (gr | wpos_c) if a.control_filter == "emulate" else (gl & gr)
            con = [("ctrl", x[0], x[1], x[2]) for x, k_ in zip(cand, keep) if k_]
            via = ["gss"] * len(fam) + ["gss" if (a_ and b_) else "w" for a_, b_, k_ in zip(gl, gr, keep) if k_]
            wpos = np.concatenate([wpos_f, wpos_c[keep]])
            allp = fam + con
            if not allp:
                continue
            S_, R_ = cp[c]
            Sloc, Rloc, PSloc, PRloc = posS[S_], posR[R_], posS[PS[c]], posR[PR[c]]
            if (PSloc < 0).any() or (PRloc < 0).any() or (len(Sg) and ((Sgl < 0).any() or (Rgl < 0).any())):
                sys.exit("internal: cell index outside the sender or receiver type")
            rr = np.arange(len(ri)) if not contact else np.where(rkeep[c][ri])[0]
            dL = (EL > 0).mean(axis=0)
            dR = (ER[rr] > 0).mean(axis=0) if len(rr) else np.zeros(ER.shape[1])
            dLx = det_block(Y, ri[rr], [gi[g] for g in Lg])
            dRx = det_block(Y, si, [gi[g] for g in Rg])
            Lp = {g: k for k, g in enumerate(Lg)}
            Rp = {g: k for k, g in enumerate(Rg)}
            li = np.array([Lp[x[2]] for x in allp])
            rj = np.array([Rp[x[3]] for x in allp])
            if len(S_):
                w, Sv, pv, pmv, psv = s_stat(EL, ER, li, rj, Sloc, Rloc, PSloc, PRloc)
            else:
                w, Sv, pv, pmv, psv = (np.full(len(allp), np.nan) for _ in range(5))
            for k, (kind, cid, L, R) in enumerate(allp):
                recs.append(dict(sample=smp, channel=c, sender=CT.get(str(sc), sc), receiver=CT.get(str(rc), rc),
                                 kind=kind, ctrl_id=cid, ligand=L, receptor=R,
                                 detL=float(dL[li[k]]), detR=float(dR[rj[k]]),
                                 detL_r=float(dLx[li[k]]), detR_s=float(dRx[rj[k]]), n_s=len(si), n_r=len(rr),
                                 n_cellpairs=len(S_), w=float(w[k]), S=float(Sv[k]), p_perm=float(pv[k]),
                                 perm_mean=float(pmv[k]), perm_sd=float(psv[k]),
                                 w_gss_pos=bool(wpos[k]), via=via[k]))
        D = pd.DataFrame(recs)
        if len(D):
            atomic_write_tsv(D, fo)
            atomic_write_text(json.dumps(dict(config=cfg, sample=smp, n_rows=len(D)), indent=1), fj)
        nr = int((D.kind == "real").sum()) if len(D) else 0
        print("  [%2d/%d] %-14s %d channels, %d real and %d control rows  %.0fs  total %.1f min"
              % (fi, len(secs), smp, len(cp), nr, len(D) - nr, time.time() - t0,
                 (time.time() - t_all) / 60), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--out", required=True, help="output prefix")
        p.add_argument("--gss_dir", required=True, help="directory with gss_spec_<section>.tsv")
        p.add_argument("--pkl_dir", required=True, help="directory with inputs_<section>.pkl")
        p.add_argument("--genes_out", required=True, help="MAGMA .genes.out keyed by gene symbol")
        p.add_argument("--hub", default="", help="receiving cell type (code or name)")
        p.add_argument("--channels", default="", help="explicit directed channels, e.g. 'Myeloid->T_cell'; overrides --hub")
        p.add_argument("--ct_names", default="", help="cell-type names in code order (comma list) or a pkl")
        p.add_argument("--mode", default="paracrine")
        p.add_argument("--samples", default="", help="comma-separated sections; default all")
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("draw", help="fixed control pairs per channel")
    common(p)
    p.add_argument("--n_ctrl", type=int, default=20000,
                   help="control pairs per channel")
    p.add_argument("--n_bin", type=int, default=10, help="detection bins for ligand and receptor")
    p.add_argument("--match_frac", type=float, default=0.5,
                   help="fraction of draws whose (ligand bin, receptor bin) follows the known pairs of the mode; "
                        "the rest are uniform over bins")
    p = sub.add_parser("score", help="S for real and control pairs per section")
    common(p)
    p.add_argument("--n_perm_e", type=int, default=200)
    p.add_argument("--K_niche", type=int, default=10)
    p.add_argument("--k_spatial", type=int, default=30)
    p.add_argument("--max_cell_pairs", type=int, default=5000)
    p.add_argument("--gss_max_pairs", type=int, default=200000, help="channel_gss.py --max_pairs used for the GSS")
    p.add_argument("--gss_seed", type=int, default=0, help="channel_gss.py --seed used for the GSS")
    p.add_argument("--control_filter", default="emulate", choices=["emulate", "gss"],
                   help="emulate: controls pass the family filter as if they were in the resource (default); "
                        "gss: both genes need positive specificity, ignoring the pair's own W (for comparison only)")
    p.add_argument("--exclude_contact_um", type=float, default=0.0,
                   help="sensitivity analysis: drop receivers with a sender-type cell within this distance (um) from "
                        "the cell pairs and permute them only among themselves; 0 = off. Use a separate --out")
    p.add_argument("--um_per_unit", type=float, default=1.0,
                   help="micrometres per coordinate unit of the pkl (0.5 for Stereo-seq DNB coordinates); only "
                        "used to convert --exclude_contact_um")
    p.add_argument("--code", default=HERE, help="directory with niches.py and channel_gss.py")
    p.add_argument("--force", action="store_true", help="recompute sections already scored")
    a = ap.parse_args()
    if a.cmd == "draw":
        cmd_draw(a)
    else:
        cmd_score(a)


if __name__ == "__main__":
    main()
