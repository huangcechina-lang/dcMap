#!/usr/bin/env python3
"""score_contact_paired.py <beyond_niche_combined.py> <main prefix> score <score options, one --samples section>

Contact exclusion on the linked cell pairs of the main run: the cell pairs are drawn as in the main run and the
pairs whose receiver has a sender-type cell within --exclude_contact_um are then dropped, so that the two runs
differ only by the exclusion. The remaining receivers are permuted among themselves within their blocks.
The section's output is removed if the cell pairs of the main run were not reproduced.
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

TAG = "pairs of the main run minus the pairs of excluded receivers"


def main():
    if len(sys.argv) < 5 or sys.argv[3] != "score":
        sys.exit(__doc__)
    prog, main_x, args = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3:]

    def opt(name):
        return args[args.index(name) + 1] if name in args else ""
    out, smp = opt("--out"), opt("--samples")
    if not out or not smp or "," in smp or not opt("--exclude_contact_um"):
        sys.exit("score_contact_paired.py: needs --out, --exclude_contact_um and exactly one section in --samples")
    fmain = os.path.join(main_x + ".score", smp + ".tsv")
    if not os.path.exists(fmain):
        sys.exit("score_contact_paired.py: the main run has no %s" % fmain)

    sys.path.insert(0, os.path.dirname(prog))
    spec = importlib.util.spec_from_file_location("beyond_niche_combined", prog)
    m = importlib.util.module_from_spec(spec)
    sys.modules["beyond_niche_combined"] = m
    spec.loader.exec_module(m)

    log = []
    orig_pairs, orig_cfg = m.cell_pairs, m.score_config

    def cell_pairs(coord, ct, sc, rc, radius, max_pairs, rng, r_keep=None):
        pr = orig_pairs(coord, ct, sc, rc, radius, max_pairs, rng, r_keep=None)
        if pr is None or r_keep is None:
            return pr
        S_, R_ = pr
        k = np.asarray(r_keep, bool)[R_] if len(R_) else np.zeros(0, bool)
        log.append((int(sc), int(rc), int(len(S_)), int(k.sum())))
        return S_[k], R_[k]

    m.cell_pairs = cell_pairs
    m.score_config = lambda a, fwd, md5: dict(orig_cfg(a, fwd, md5), contact_pairs=TAG)
    sys.argv = [prog] + args
    try:
        m.main()
    except SystemExit as e:
        if e.code not in (0, None):
            raise
    if not log:
        print("[paired] %s: nothing scored in this call (done before with the same settings)" % smp)
        return
    fo = os.path.join(out + ".score", smp + ".tsv")
    A = pd.read_csv(fmain, sep="\t", usecols=["channel", "n_cellpairs"]).drop_duplicates("channel")
    B = pd.read_csv(fo, sep="\t", usecols=["channel", "n_cellpairs"]).drop_duplicates("channel")
    na = {c.split(":")[0]: int(n) for c, n in zip(A.channel, A.n_cellpairs)}
    nb = {c.split(":")[0]: int(n) for c, n in zip(B.channel, B.n_cellpairs)}
    bad = []
    for sc, rc, n0, n1 in log:
        key = "%d->%d" % (sc, rc)
        if key in na and na[key] != n0:
            bad.append("%s: %d pairs drawn here, %d in the main run" % (key, n0, na[key]))
        if key in nb and nb[key] != n1:
            bad.append("%s: %d pairs after the exclusion, %d written" % (key, n1, nb[key]))
        print("[paired] %s %s: %d pairs of the main run, %d left after the exclusion (%.1f%%)"
              % (smp, key, n0, n1, 100.0 * n1 / n0 if n0 else float("nan")))
    if bad:
        for f in (fo, fo[:-4] + ".json"):
            if os.path.exists(f):
                os.remove(f)
        sys.exit("score_contact_paired.py: %s: the main run's pairs were not reproduced; the section's output was "
                 "removed.\n  " % smp + "\n  ".join(bad))


if __name__ == "__main__":
    main()
