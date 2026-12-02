"""Summary of one tissue over traits, and replication.

Per trait, over heterotypic channels, with P_adj the multiplicity-adjusted P within trait and model:
  adjusted   P_adj(M) <= alpha and P_shift(M) <= alpha for the adjusted model M (default M1f)
  pairing    the same channel has q_partner <= alpha in the partner shuffle
The receiving cell type of a trait is the cell type with P_iut_holm <= alpha in the receiver test.
"""
import glob
import os

import numpy as np
import pandas as pd

from .common import add_adjusted, bh, close_run, die, is_archived, log, open_run, read_tsv, write_tsv


def _read_all(pattern):
    fs = [f for f in sorted(glob.glob(pattern)) if not is_archived(f)]
    return (pd.concat([read_tsv(f) for f in fs], ignore_index=True) if fs else None), fs


def channel_summary(C, alpha, model, partner=None, rule="maxT"):
    """One row per trait; partner: DataFrame(trait, sender, receiver, q_partner) or None."""
    rows = []
    C, pcol, _ = add_adjusted(C, rule)
    qcol = "P_adj"
    het = C[(C.sender != C.receiver) & ~C.model.isin(["ROLE_R", "ROLE_L", "NODE", "NODE_J"])]
    pq = {}
    if partner is not None:
        pq = {(t, s, r): q for t, s, r, q in zip(partner.trait.astype(str), partner.sender.astype(str),
                                                 partner.receiver.astype(str), partner.q_partner)}
    for tr, d in het.groupby("trait"):
        row = dict(trait=tr, n_channels=int(d[d.model == "M0"].shape[0]), P_used=pcol, adjusted_model=model,
                   rule=rule, adj_source="/".join(sorted(set(d.adj_source[d.model == model]))))
        for m, g in d.groupby("model"):
            g = g.dropna(subset=[pcol])
            if not len(g):
                continue
            row["n_sig_%s" % m] = int((g[qcol] <= alpha).sum())
            row["minP_%s" % m] = float(g[pcol].min())
            if m != model:
                continue
            ok = (g[qcol] <= alpha).to_numpy().copy()
            if "P_shift" in g.columns:
                ok &= (g.P_shift <= alpha).to_numpy()
            names = ["%s->%s" % (s, r) for s, r in zip(g.sender, g.receiver)]
            qp = np.array([pq.get((str(tr), str(s), str(r)), np.nan) for s, r in zip(g.sender, g.receiver)])
            both = ok & (qp <= alpha)
            best = g.sort_values(pcol).iloc[0]
            row.update(n_adjusted=int(ok.sum()), adjusted=";".join(n for n, k in zip(names, ok) if k),
                       n_adjusted_pairing=int(both.sum()),
                       adjusted_pairing=";".join(n for n, k in zip(names, both) if k),
                       partner_available=bool(np.isfinite(qp).any()),
                       best_channel="%s->%s" % (best.sender, best.receiver), best_P=float(best[pcol]),
                       best_P_adj=float(best[qcol]),
                       best_P_shift=float(best.P_shift) if "P_shift" in g.columns else np.nan)
        rl = C[(C.trait == tr) & C.model.isin(["ROLE_R", "ROLE_L"])].dropna(subset=[pcol])
        if len(rl):
            sig = rl[rl[qcol] <= alpha]
            row["role_sig"] = ";".join("%s:%s" % (m, r if m == "ROLE_R" else s)
                                       for m, s, r in zip(sig.model, sig.sender, sig.receiver))
        nd = C[(C.trait == tr) & (C.model == "NODE_J")].dropna(subset=[pcol])
        if len(nd):
            row["node_sig"] = ";".join(nd.sender[nd[qcol] <= alpha])
        rows.append(row)
    return pd.DataFrame(rows)


def hub_summary(tdir, score, model, out, exclude=()):
    """Receiver and sender tests of every trait for the adjusted model, with the rank of each trait among all traits.
"""
    H, _ = _read_all(os.path.join(tdir, "channel", score, "*", "hub_test.tsv"))
    if H is None or model not in set(H.model):
        return None
    H = H[H.model == model].copy()
    H["trait"] = H.trait.astype(str)
    H = H[~H.trait.isin(list(exclude))]
    H["type"] = H["type"].astype(str)
    lev = np.where(H.role == "receiver", H.in_mean, H.out_mean)
    H["level"] = lev
    g = H.groupby(["type", "role"])
    H["rank_level"] = g["level"].rank(ascending=False, method="min")
    H["rank_diff"] = g["diff"].rank(ascending=False, method="min")
    H["n_traits"] = g["trait"].transform("size")
    H = H.sort_values(["role", "P_iut", "trait"]).reset_index(drop=True)
    write_tsv(H, os.path.join(out, "hub_summary.tsv"))
    return H


def verdict(r, n_traits, top_frac):
    n0 = int(r.get("n_sig_M0", 0) or 0)
    na = int(r.get("n_adjusted", 0) or 0)
    nb = int(r.get("n_adjusted_pairing", 0) or 0)
    top = r.get("rank", np.nan) <= max(1, np.ceil(top_frac * n_traits))
    if nb > 0:
        return "PASS" if top else "PASS-NOT-SPECIFIC"
    if na > 0:
        return "ADJUSTED-ONLY" if bool(r.get("partner_available", False)) else \
            "ADJUSTED-ONLY (partner test not run)"
    return "NODE-LEVEL" if n0 > 0 else "NULL"


def run(a):
    tdir = a.tissue_dir.rstrip("/")
    C, fs = _read_all(os.path.join(tdir, "channel", a.score, "*", "channel_test.tsv"))
    if C is None:
        die("no channel results under %s/channel/%s" % (tdir, a.score))
    if a.model not in set(C.model):
        die("model %s is not in the channel results (have: %s)" % (a.model, ", ".join(sorted(set(C.model)))))
    out = os.path.join(tdir, "gate", a.score)
    targets = [t for t in a.target.split(",") if t]
    rule = getattr(a, "rule", "maxT")
    exclude = [t for t in (getattr(a, "exclude", "") or "").split(",") if t]
    rec = open_run(out, "gate", dict(score=a.score, target=targets, alpha=a.alpha, top_frac=a.top_frac,
                                     model=a.model, partner_dir=a.partner_dir, rule=rule, exclude=exclude), fs)
    for c in ("sender", "receiver"):
        C[c] = C[c].fillna("").astype(str)
    C["trait"] = C.trait.astype(str)
    C = C[~C.trait.isin(exclude)]
    Pt, _ = _read_all(os.path.join(tdir, a.partner_dir, "*", "partner_shuffle.tsv"))
    part = None
    if Pt is not None:
        pm = a.model if a.model in set(Pt.model) else None
        if pm is None:
            log("  [gate] partner results hold no model %s (have %s): the pairing criterion is not applied"
                % (a.model, ", ".join(sorted(set(Pt.model)))))
        else:
            part = Pt[(Pt.sender.astype(str) != Pt.receiver.astype(str)) & (Pt.model == pm)]
    S = channel_summary(C, a.alpha, a.model, part, rule)
    rule_txt = add_adjusted(C, rule)[2]
    hub = hub_summary(tdir, a.score, a.model, out, exclude)
    H = C[(C.sender != C.receiver) & (C.model == a.model)].copy()
    pc = "P_gc" if "P_gc" in H.columns and H.P_gc.notna().any() else "P_t"
    H["q_panel"] = bh(H[pc].to_numpy(float))
    H["channel"] = H.sender + "->" + H.receiver
    okp = H.q_panel <= a.alpha
    if "P_shift" in H.columns:
        okp &= (H.P_shift <= a.alpha) | H.P_shift.isna()
    H["okp"] = okp
    hp = H.groupby("trait")
    pan = pd.DataFrame(dict(min_q_panel=hp.q_panel.min(), n_panel=hp.okp.sum().astype(int)))
    pan["panel"] = pd.Series({t: ";".join(d.channel[d.okp]) for t, d in hp})
    pan = pan.rename_axis("trait").reset_index()
    S = S.merge(pan, on="trait", how="left")
    write_tsv(H.sort_values(pc)[["trait", "channel", "t", pc, "q_panel"] +
                                [c for c in ("P_shift",) if c in H.columns]].head(200),
              os.path.join(out, "panel_top.tsv"))
    Pp, _ = _read_all(os.path.join(tdir, "pair", "*", "pair_test.tsv"))
    if Pp is not None:
        Pp["trait"] = Pp.trait.astype(str)
        sig = Pp[Pp.sig_two_end.astype(bool)]
        names = (sig.ligand.astype(str) + "-" + sig.receptor.astype(str)).groupby(sig.trait).agg(
            lambda v: ";".join(list(v)[:10]))
        g = Pp.groupby("trait")
        tab = pd.DataFrame(dict(n_pairs=g.size(), n_two_end=g.sig_two_end.sum().astype(int),
                                n_maxT_min=g.P_maxT_min.agg(lambda v: int((v <= a.alpha).sum()))))
        tab["two_end_pairs"] = names.reindex(tab.index).fillna("")
        S = S.merge(tab.reset_index(), on="trait", how="left")
    Ps, _ = _read_all(os.path.join(tdir, "pair", "*", "pairing_summary.tsv"))
    if Ps is not None:
        Ps["trait"] = Ps.trait.astype(str)
        q = Ps[np.isclose(Ps.top_q, 0.10)][["trait", "observed", "expected", "P"]]
        S = S.merge(q.rename(columns=dict(observed="conc10_obs", expected="conc10_exp", P="conc10_P")),
                    on="trait", how="left")
    if part is not None:
        h = part.assign(trait=part.trait.astype(str)).groupby("trait")
        S = S.merge(pd.DataFrame(dict(n_partner_sig=h.q_partner.agg(lambda v: int((v <= a.alpha).sum())),
                                      partner_minP=h.P_partner.min())).reset_index(), on="trait", how="left")
    mp = "minP_%s" % a.model
    S["rank"] = S[mp].rank(method="min")
    S["verdict"] = [verdict(r, len(S), a.top_frac) for _, r in S.iterrows()]
    S = S.sort_values(mp).reset_index(drop=True)
    write_tsv(S, os.path.join(out, "trait_summary.tsv"))
    src = sorted(set("/".join(S.adj_source.dropna().astype(str)).split("/")) - {""})
    lines = ["# Summary - %s, score %s, adjusted model %s" % (os.path.basename(tdir), a.score, a.model), "",
             "%d traits; alpha %.2g. adjusted = P_adj(%s) and P_shift(%s) <= alpha; pairing = q_partner <= alpha for "
             "the same channel." % (len(S), a.alpha, a.model, a.model),
             "P_adj: %s. Used here: %s." % (rule_txt, ", ".join(src) or "-")]
    if exclude:
        lines.append("Not part of the panel (--exclude): %s." % ", ".join(exclude))
    if rule == "maxT" and "Holm" in src:
        lines.append("Some traits have no P_maxT: Holm stands in for them. It is the "
                     "conservative side; rerun `channel` for the final numbers.")
    lines.append("")
    rows = []
    for t in targets:
        r = S[S.trait == t]
        if not len(r):
            lines.append("- %s: no results" % t)
            continue
        r = r.iloc[0]
        rows.append(dict(trait=t, verdict=r.verdict, n_sig_M0=int(r.get("n_sig_M0", 0) or 0),
                         n_adjusted=int(r.get("n_adjusted", 0) or 0),
                         n_adjusted_pairing=int(r.get("n_adjusted_pairing", 0) or 0), rank=r["rank"],
                         n_traits=len(S), adjusted=r.get("adjusted", ""),
                         adjusted_pairing=r.get("adjusted_pairing", "")))
        lines.append("- **%s: %s** - significant in M0: %d; adjusted: %d (%s); adjusted and pairing: %d (%s); "
                     "rank of the trait by smallest P(%s): %d of %d"
                     % (t, r.verdict, rows[-1]["n_sig_M0"], rows[-1]["n_adjusted"], r.get("adjusted", "") or "none",
                        rows[-1]["n_adjusted_pairing"], r.get("adjusted_pairing", "") or "none", a.model,
                        int(r["rank"]), len(S)))
        if hub is not None:
            h = hub[(hub.trait == t) & (hub.role == "receiver")].sort_values("P_iut")
            if len(h):
                ok = h[h.P_iut_holm <= a.alpha]
                b0 = h.iloc[0]
                lines.append("  - receiver test (%s): %s. Strongest: %s - mean statistic into it %.2f (P %.3g, rank "
                             "%d of %d traits), into minus out %.2f (P %.3g, rank %d), P_iut %.3g, Holm over cell "
                             "types %.3g"
                             % (a.model, ("receiving cell type: " + ", ".join(ok.type)) if len(ok) else
                                "no cell type passes", b0.type, b0.in_mean, b0.P_level, int(b0.rank_level),
                                int(b0.n_traits), b0["diff"], b0.P_diff, int(b0.rank_diff), b0.P_iut, b0.P_iut_holm))
    lines += ["", "What a verdict supports: PASS - a channel-level association that depends on the "
              "ligand-receptor pairing. ADJUSTED-ONLY - a channel-level association: the channel score is associated "
              "with the trait beyond the node and role terms; no statement about pairing. NODE-LEVEL - a cell-type "
              "and role enrichment. NULL - nothing to report."]
    others = S[~S.trait.isin(targets)]
    if len(others):
        vc = others.verdict.value_counts()
        lines += ["", "Other traits (%d): %s" % (len(others), "; ".join("%s %d" % kv for kv in vc.items())),
                  "Other traits with verdict PASS: %s" % (", ".join(others.trait[others.verdict == "PASS"]) or "none")]
    pw = S[S.n_panel.fillna(0) > 0]
    nother = int((~S.trait.isin(targets)).sum())
    nhit = int((S[~S.trait.isin(targets)].n_adjusted.fillna(0) > 0).sum())
    lines += ["", "Reading the panel: the verdicts use the within-trait adjustment, which is the rule of the "
              "method. With family-wise control a trait without any signal shows at least one adjusted channel "
              "with probability <= %.2g, so about %.1f of the %d other "
              "traits are expected to do so by chance; %d do."
              % (a.alpha, a.alpha * nother, nother, nhit),
              "Panel-level q for reference (BH over all %d trait x channel tests of %s, on %s): %s"
              % (len(H), a.model, pc, "; ".join("%s (%s; q %.3g)" % (t, c, q) for t, c, q in
                                                 zip(pw.trait, pw.panel, pw.min_q_panel)) or "nothing <= alpha"),
              "The panel-level q matters only for a trait that was not named in advance and is to be reported "
              "as a finding; for such a trait, independent replication is the alternative."]
    lines += ["", "Full table: trait_summary.tsv", ""]
    open(os.path.join(out, "GATE.md"), "w").write("\n".join(lines))
    write_tsv(pd.DataFrame(rows), os.path.join(out, "gate1.tsv"))
    log("\n".join(lines))
    close_run(out, rec, n_traits=len(S))


def replicate(a):
    """A channel that passed in discovery is replicated when its coefficient is positive and P(M) <= alpha, one-sided,
    in the replication set; channels are matched by cell-type names."""
    from scipy import stats
    rt = getattr(a, "repl_trait", "") or a.trait
    if rt == a.trait and os.path.abspath(a.disc_dir) == os.path.abspath(a.repl_dir):
        log("[replicate] note: the same tissue and the same trait - this compares a result with itself")
    out = os.path.join(a.out_dir, a.score, a.trait if rt == a.trait else "%s_vs_%s" % (a.trait, rt))
    fd = os.path.join(a.disc_dir, "channel", a.score, a.trait, "channel_test.tsv")
    fr = os.path.join(a.repl_dir, "channel", a.score, rt, "channel_test.tsv")
    for f in (fd, fr):
        if not os.path.exists(f):
            die("missing %s" % f)
    rec = open_run(out, "replicate", dict(disc=os.path.abspath(a.disc_dir), repl=os.path.abspath(a.repl_dir),
                                          score=a.score, trait=a.trait, repl_trait=rt, model=a.model,
                                          alpha=a.alpha, rule=getattr(a, "rule", "maxT")), [fd, fr])
    D, R = read_tsv(fd), read_tsv(fr)
    rule = getattr(a, "rule", "maxT")
    D, pcol, _ = add_adjusted(D, rule)
    R, _, _ = add_adjusted(R, rule)
    qcol = "P_adj"

    def prep(X, tag):
        X = X[(X.model == a.model) & (X.sender.astype(str) != X.receiver.astype(str))].dropna(subset=["t"])
        cols = ["sender", "receiver", "t", "beta_std", pcol, qcol] + (["P_shift"] if "P_shift" in X.columns else [])
        return X[cols].rename(columns={c: "%s_%s" % (c, tag) for c in cols[2:]})

    M = prep(D, "disc").merge(prep(R, "repl"), on=["sender", "receiver"], how="outer")
    ok = M["%s_disc" % qcol] <= a.alpha
    if "P_shift_disc" in M.columns:
        ok &= M.P_shift_disc <= a.alpha
    M["pass_disc"] = ok.fillna(False)
    M["replicated"] = M.pass_disc & (M.t_repl > 0) & (M["%s_repl" % pcol] <= a.alpha)
    M["in_both"] = M.t_disc.notna() & M.t_repl.notna()
    both = M[M.in_both]
    if not len(both):
        die("no channel is shared by the two tissues: their cell-type names differ (%s ... vs %s ...). Channels "
            "are matched by name; harmonise the names first." % (sorted(set(D.sender.astype(str)))[:4],
                                                              sorted(set(R.sender.astype(str)))[:4]))
    rho = float(stats.spearmanr(both.t_disc, both.t_repl)[0]) if len(both) >= 4 else float("nan")
    M = M.sort_values("%s_disc" % pcol)
    write_tsv(M, os.path.join(out, "replication.tsv"))
    npass = int((M.pass_disc & M.in_both).sum())
    hd, hr = (os.path.join(os.path.dirname(f), "hub_test.tsv") for f in (fd, fr))
    nhub = nhub_rep = 0
    if os.path.exists(hd) and os.path.exists(hr):
        def hp(f, tag):
            X = read_tsv(f)
            X = X[(X.model == a.model)]
            cols = ["in_mean", "out_mean", "diff", "P_level", "P_diff", "P_iut", "P_iut_holm"]
            return X[["type", "role"] + cols].rename(columns={c: "%s_%s" % (c, tag) for c in cols})
        Hh = hp(hd, "disc").merge(hp(hr, "repl"), on=["type", "role"], how="outer")
        Hh["pass_disc"] = (Hh.P_iut_holm_disc <= a.alpha).fillna(False)
        Hh["replicated"] = Hh.pass_disc & (Hh.P_iut_repl <= a.alpha)
        Hh["level_repl"] = Hh.pass_disc & (Hh.P_level_repl <= a.alpha)
        write_tsv(Hh.sort_values(["role", "P_iut_disc"]), os.path.join(out, "replication_hub.tsv"))
        rec_ = Hh[Hh.role == "receiver"]
        nhub, nhub_rep = int(rec_.pass_disc.sum()), int(rec_.replicated.sum())
    summ = dict(trait=a.trait, repl_trait=rt, model=a.model, n_receiver_discovery=nhub, n_receiver_replicated=nhub_rep,
                n_shared_channels=len(both), n_pass_discovery=int(M.pass_disc.sum()),
                n_pass_testable=npass, n_replicated=int(M.replicated.sum()), spearman_t=rho,
                same_sign=float((np.sign(both.t_disc) == np.sign(both.t_repl)).mean()) if len(both) else np.nan)
    write_tsv(pd.DataFrame([summ]), os.path.join(out, "replication_summary.tsv"))
    log("[replicate] %s%s, %s: %d shared channels; passed in discovery %d (testable %d); replicated %d; Spearman of "
        "t %.3f; receiving cell types in discovery %d, replicated %d"
        % (a.trait, "" if rt == a.trait else " -> %s" % rt, a.model, len(both), summ["n_pass_discovery"], npass,
           summ["n_replicated"], rho, nhub, nhub_rep))
    close_run(out, rec, **summ)
