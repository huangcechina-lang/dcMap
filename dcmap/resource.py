"""Ligand-receptor resource: classes of single-gene pairs.

Complexes are expanded into single-gene subunit pairs. Each pair is assigned one class from its records:
  secreted_curated   a 'secreted' record that CellChat also lists
  secreted_omnipath  'secreted' records from OmniPath only
  contact, ecm       as in the resource
  non_protein        only non-protein records
  other              only records without a category
The classification uses the resource file only.
"""
import re

import pandas as pd

from .common import die, log

PRIORITY = ["secreted", "contact", "ecm", "non_protein", "other"]
ACCESSION = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
PRIMARY_CLASSES = ("secreted_curated", "secreted_omnipath")


GENE_PLAIN = re.compile(r"^[A-Z][A-Z0-9]*$")
GENE_HYPHEN = re.compile(r"^(?:HLA|MT)-[A-Z0-9]+$|^[A-Z][A-Z0-9]*-(?:AS|DT|IT|OT)?[0-9]*$")
ACCESSION_OK = re.compile(r"^P2RY[0-9]+$")


def is_symbol(tok):
    """True for a gene symbol; False for accessions, complex names and metabolite labels."""
    if not tok:
        return False
    if ACCESSION.match(tok) and not ACCESSION_OK.match(tok):
        return False
    return bool(GENE_PLAIN.match(tok) or GENE_HYPHEN.match(tok))


def classify(resource_tsv):
    R = pd.read_csv(resource_tsv, sep="\t", dtype=str, keep_default_na=False).fillna("")
    need = {"pair", "ligand", "receptor", "mode", "source"}
    if not need <= set(R.columns):
        die("%s: need columns %s" % (resource_tsv, sorted(need)))
    R["first_mode"] = R["mode"].str.lower().str.split(";").str[0].str.strip()
    unknown = sorted(set(R.first_mode) - set(PRIORITY))
    if unknown:
        die("unknown mode(s) in the resource: %s" % unknown)
    rows = []
    for r in R.itertuples():
        ls = [x.strip().upper() for x in r.ligand.split("_") if x.strip()]
        rs = [x.strip().upper() for x in r.receptor.split("_") if x.strip()]
        cx = len(ls) > 1 or len(rs) > 1
        for L in ls:
            for Rc in rs:
                rows.append((L, Rc, r.first_mode, "CellChat" in r.source, cx, r.pair))
    E = pd.DataFrame(rows, columns=["ligand", "receptor", "first_mode", "cellchat", "complex", "record"])

    def agg(g):
        modes = set(g.first_mode)
        sec = g[g.first_mode == "secreted"]
        if len(sec):
            cls = "secreted_curated" if sec.cellchat.any() else "secreted_omnipath"
        else:
            cls = next(m for m in PRIORITY if m in modes)
        return pd.Series(dict(
            pair_class=cls,
            modes=";".join(m for m in PRIORITY if m in modes),
            analysed_as_paracrine=bool(modes & {"secreted", "other", "non_protein"}),
            n_records=len(g), only_complex=bool(g.complex.all()), cellchat=bool(g.cellchat.any()),
            records=";".join(sorted(set(g.record))[:6])))

    P = E.groupby(["ligand", "receptor"], sort=True).apply(agg, include_groups=False).reset_index() \
        if _has_include_groups() else E.groupby(["ligand", "receptor"], sort=True).apply(agg).reset_index()
    P["symbol_ok"] = [is_symbol(a) and is_symbol(b) for a, b in zip(P.ligand, P.receptor)]
    P["self_pair"] = P.ligand == P.receptor
    P["primary"] = P.pair_class.isin(PRIMARY_CLASSES) & P.symbol_ok & ~P.self_pair
    return R, P


def _has_include_groups():
    import inspect
    from pandas.core.groupby import DataFrameGroupBy
    return "include_groups" in inspect.signature(DataFrameGroupBy.apply).parameters


def summary(P):
    par = P[P.analysed_as_paracrine]
    L = ["Single-gene pairs after complex expansion: %d; analysed as 'paracrine' by prepare_inputs: %d"
         % (len(P), len(par)), "", "Among the pairs analysed as paracrine:"]
    for c, n in par.pair_class.value_counts().items():
        L.append("  %-18s %5d  (%.1f%%)" % (c, n, 100 * n / len(par)))
    L += ["  not a gene symbol (accession / metabolite label): %d" % int((~par.symbol_ok).sum()),
          "  arise only from complex expansion: %d (%.1f%%)" % (int(par.only_complex.sum()),
                                                                100 * par.only_complex.mean()),
          "  self pairs (ligand = receptor): %d" % int(par.self_pair.sum()),
          "", "Primary family (secreted_curated + secreted_omnipath, gene symbols, no self pairs): %d pairs, "
          "%d genes" % (int(P.primary.sum()), len(set(P.ligand[P.primary]) | set(P.receptor[P.primary]))),
          "  of which secreted_curated (tier 1): %d" % int((P.primary & (P.pair_class == "secreted_curated")).sum())]
    return "\n".join(L)


def load_clean(path, classes=PRIMARY_CLASSES):
    """Pairs of the requested classes from the table written by `dcmap resource`."""
    P = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).fillna("")
    for c in ("symbol_ok", "self_pair", "primary", "analysed_as_paracrine", "only_complex", "cellchat"):
        if c in P.columns:
            P[c] = P[c].astype(str).str.lower().eq("true")
    keep = P.pair_class.isin(set(classes)) & P.symbol_ok & ~P.self_pair
    return P[keep].reset_index(drop=True)


def run(a):
    from .common import close_run, open_run, write_tsv
    import os
    rec = open_run(a.out_dir, "resource", dict(resource=os.path.abspath(a.resource)), [a.resource])
    R, P = classify(a.resource)
    write_tsv(P, os.path.join(a.out_dir, "lr_pairs_classified.tsv"))
    def ok(r):
        toks = [x.strip().upper() for x in (r.ligand + "_" + r.receptor).split("_") if x.strip()]
        return r.first_mode == "secreted" and all(is_symbol(t) for t in toks)
    keep = R[[ok(r) for r in R.itertuples()]].drop(columns=["first_mode"])
    write_tsv(keep, os.path.join(a.out_dir, "LR_pairs_primary_records.tsv"))
    txt = summary(P)
    open(os.path.join(a.out_dir, "lr_resource_report.txt"), "w").write(txt + "\n")
    log(txt)
    log("records kept in LR_pairs_primary_records.tsv (original format): %d of %d" % (len(keep), len(R)))
    close_run(a.out_dir, rec, n_pairs=len(P), n_primary=int(P.primary.sum()), n_primary_records=len(keep))
