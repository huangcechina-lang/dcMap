#!/usr/bin/env python3
r"""Beyond-niche axis: permutation P values combined over donors.

Input: <prefix>.score/<section>.tsv of beyond_niche_combined.py, with the permutation P (p_perm) and the
studentized statistic S of every annotated and control pair on every channel.

  1. a section enters when S is defined;
  2. one P per donor: the smallest p_perm of the donor's sections times their number (at most 1);
  3. Fisher's combination over donors;
  4. the pair passes on a channel when P_fisher <= --alpha.
The same rule is applied to the control pairs, and each pair of --pairs is compared with its --k nearest control
pairs of the channel (nearest in logit detection of the ligand in senders and of the receptor in receivers).

  python niche_perm_fisher.py --score_dir bn.score --out beyond_niche [--donor_regex '\.[0-9]+$']
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

TAB = "\t"
USE = ["sample", "channel", "sender", "receiver", "kind", "ctrl_id", "ligand", "receptor", "detL", "detR", "S",
       "p_perm"]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def read_scores(score_dir):
    files = sorted(glob.glob(os.path.join(score_dir, "*.tsv")))
    if not files:
        sys.exit("no section files in %s" % score_dir)
    out = []
    for f in files:
        d = pd.read_csv(f, sep=TAB, usecols=USE, dtype={"ctrl_id": str, "ligand": str, "receptor": str},
                        keep_default_na=False, na_values=["", "nan", "NaN"])
        d["pid"] = np.where(d.kind == "real", d.ligand + "|" + d.receptor + "|" + d.channel, d.ctrl_id.astype(str))
        d = d[np.isfinite(d.S) & np.isfinite(d.p_perm)]
        out.append(d[["sample", "channel", "sender", "receiver", "kind", "pid", "ligand", "receptor", "detL", "detR",
                      "S", "p_perm"]])
        print("  %s: %d informative rows" % (os.path.basename(f), len(d)), flush=True)
    return pd.concat(out, ignore_index=True)


def combine(D, donor_regex, alpha):
    D = D.copy()
    D["donor"] = D["sample"].map(lambda s: re.sub(donor_regex, "", s) if donor_regex else s)
    D["lL"], D["lR"] = logit(D.detL), logit(D.detR)
    g = D.groupby(["pid", "donor"], sort=False)
    pd_ = g.p_perm.min() * g.p_perm.size()
    pd_ = pd_.clip(upper=1.0).rename("p_donor").reset_index()
    pd_["x"] = -2.0 * np.log(pd_.p_donor)
    pd_["hit"] = pd_.p_donor <= 0.05
    a = pd_.groupby("pid", sort=False).agg(n_donors=("x", "size"), X=("x", "sum"), k_donors=("hit", "sum"))
    a["P_fisher"] = stats.chi2.sf(a.X, 2 * a.n_donors)
    a["P_count"] = stats.binom.sf(a.k_donors - 1, a.n_donors, 0.05)
    b = D.groupby("pid", sort=False).agg(kind=("kind", "first"), channel=("channel", "first"),
                                         sender=("sender", "first"), receiver=("receiver", "first"),
                                         ligand=("ligand", "first"), receptor=("receptor", "first"),
                                         n_sections=("S", "size"), S_median=("S", "median"),
                                         lL=("lL", "mean"), lR=("lR", "mean"))
    R = b.join(a)
    R["passes"] = R.P_fisher <= alpha
    R["det_score"] = (R.lL + R.lR) / 2
    return R.reset_index()


def nearest_controls(R, row, k):
    C = R[(R.kind == "ctrl") & (R.channel == row.channel)]
    if not len(C):
        return np.nan, np.nan, 0
    d = np.hypot(C.lL.to_numpy() - row.lL, C.lR.to_numpy() - row.lR)
    ix = np.argsort(d, kind="mergesort")[:k]
    c = C.iloc[ix]
    return float(c.passes.mean()), float((1 + (c.P_fisher <= row.P_fisher).sum()) / (1 + len(c))), len(c)


def report(R, alpha, pairs, k, out, donors_note):
    real, ctrl = R[R.kind == "real"], R[R.kind == "ctrl"]
    L = ["beyond-niche axis by the within-niche permutation test, Fisher over donors (alpha %g)" % alpha,
         "  %s" % donors_note,
         "  real pair x channel rows with >= 1 informative section: %d; control rows: %d" % (len(real), len(ctrl)), ""]

    def rate(d):
        return "%.4f (%d / %d)" % (d.passes.mean(), int(d.passes.sum()), len(d)) if len(d) else "NA"

    L.append("Share passing (P_fisher <= alpha); the nominal level of the test under its own null is alpha")
    L.append("  all rows                 real %s   control %s" % (rate(real), rate(ctrl)))
    nmax = int(R.n_donors.max())
    half = R.n_donors >= max(1, nmax // 2)
    L.append("  rows with >= %d donors    real %s   control %s" % (max(1, nmax // 2), rate(real[half[real.index]]),
                                                                   rate(ctrl[half[ctrl.index]])))
    if len(ctrl) >= 50:
        edges = np.quantile(ctrl.det_score, np.linspace(0, 1, 11))
        edges[0], edges[-1] = -np.inf, np.inf
        L.append("  by decile of control detection (decile: real / control):")
        for i in range(10):
            a_, b_ = real[(real.det_score > edges[i]) & (real.det_score <= edges[i + 1])], \
                ctrl[(ctrl.det_score > edges[i]) & (ctrl.det_score <= edges[i + 1])]
            L.append("    dec%02d   real %-22s control %s" % (i + 1, rate(a_), rate(b_)))
    L.append("")
    L.append("Pairs of interest (every channel; 'matched' = the %d nearest control pairs of the channel)" % k)
    rows = []
    for pr in pairs:
        lg, rc = pr.split("-", 1)
        for _, r in real[(real.ligand == lg) & (real.receptor == rc)].sort_values("P_fisher").iterrows():
            share, pm, n = nearest_controls(R, r, k)
            rows.append(dict(pair=pr, sender=r.sender, receiver=r.receiver, n_sections=int(r.n_sections),
                             n_donors=int(r.n_donors), k_donors=int(r.k_donors), S_median=r.S_median,
                             P_fisher=r.P_fisher, P_count=r.P_count, passes=bool(r.passes),
                             matched_controls_passing=share, P_among_matched_controls=pm, n_matched=n))
            L.append("  %-14s %s->%s  sections %d, donors %d (P_donor <= 0.05 in %d)  median S %.2f  P_fisher %.4g  %s"
                     "   | matched controls passing %.3f; P among them %.3f"
                     % (pr, r.sender, r.receiver, r.n_sections, r.n_donors, r.k_donors, r.S_median, r.P_fisher,
                        "PASS" if r.passes else "-", share, pm))
    L.append("")
    L.append("Reading: P_fisher answers 'is the coupling of this pair explained by niche composition?'. "
             "'P among matched controls' answers 'is it stronger than for random gene pairs with the same "
             "expression?'. Report both.")
    txt = "\n".join(L) + "\n"
    open(out + ".summary.txt", "w").write(txt)
    cols = ["kind", "channel", "sender", "receiver", "ligand", "receptor", "n_sections", "n_donors", "k_donors",
            "S_median", "det_score", "P_fisher", "P_count", "passes"]
    real[cols].sort_values("P_fisher").to_csv(out + ".real.tsv", sep=TAB, index=False)
    pd.DataFrame(rows).to_csv(out + ".pairs.tsv", sep=TAB, index=False)
    print(txt)
    print("written: %s.summary.txt, .real.tsv, .pairs.tsv" % out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score_dir")
    ap.add_argument("--out")
    ap.add_argument("--donor_regex", default="", help="removed from the section name to give the donor "
                                                      "(e.g. '\\.[0-9]+$'); empty = one donor per section")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--pairs", default="", help="pairs to list in the summary, e.g. APOE-SORL1,CLU-TREM2")
    ap.add_argument("--k", type=int, default=200, help="nearest control pairs for the matched comparison")
    a = ap.parse_args()
    if not a.score_dir or not a.out:
        sys.exit("--score_dir and --out are required")
    D = read_scores(a.score_dir)
    R = combine(D, a.donor_regex, a.alpha)
    nd = D["sample"].map(lambda s: re.sub(a.donor_regex, "", s) if a.donor_regex else s).nunique()
    report(R, a.alpha, [p for p in a.pairs.split(",") if p], a.k, a.out,
           "%d sections, %d donors%s" % (D["sample"].nunique(), nd,
                                         "" if a.donor_regex else " (every section counted as its own donor)"))


if __name__ == "__main__":
    main()
