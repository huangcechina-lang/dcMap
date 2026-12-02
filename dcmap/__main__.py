"""dcMap command line:  python -m dcmap <command> [options]     (python -m dcmap <command> -h for options)"""
import argparse
import os
import sys

from . import __version__


def _trait_args(p):
    p.add_argument("--trait", required=True)
    p.add_argument("--manifest", required=True, help="trait <TAB> symbol .genes.out")
    p.add_argument("--raw_map", required=True, help="genes_raw_map.tsv (trait, raw, sibling_out, status)")
    p.add_argument("--raw_dir", default="", help="directory with <trait>.genes.raw (checked before the map)")
    p.add_argument("--data_root", default=os.environ.get("DCMAP_DATA", ""),
                   help="root for relative paths in the manifest and the map")


def _annot_args(p):
    p.add_argument("--nodes_dir", required=True, help="<tissue>/nodes/merged")
    p.add_argument("--resource_clean", default="", help="lr_pairs_classified.tsv from `dcmap resource`")
    p.add_argument("--mode", default="paracrine")


def _fit_args(p):
    p.add_argument("--ridge_delta", type=float, default=0.1,
                   help="working covariance = R + (|min eigenvalue| + delta) I")
    p.add_argument("--transform", default="trunc5", choices=["trunc5", "log"],
                   help="scores and specificities: truncated at mean +- 5 SD (MAGMA's rule), or log1p first")
    p.add_argument("--drop_regions", default="", help="e.g. 6:25-34 (Mb, GRCh37); default none")
    p.add_argument("--min_det", type=float, default=0.0,
                   help="channel, partner: leave out ligand/receptor genes detected in less than this fraction "
                        "of the cells of every cell type (node_det.tsv); default 0 = keep all")
    p.add_argument("--seed", type=int, default=1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dcmap", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("resource", help="classify the ligand-receptor resource")
    p.add_argument("--resource", required=True)
    p.add_argument("--out_dir", required=True)

    p = sub.add_parser("units", help="coordinate-unit check of a tissue's sections")
    p.add_argument("--pkl_dir", required=True)
    p.add_argument("--gss_dir", default="")
    p.add_argument("--legacy", default="")
    p.add_argument("--out", default="")

    p = sub.add_parser("node-section", help="cell-type statistics of one section")
    p.add_argument("--pkl", required=True)
    p.add_argument("--out_dir", required=True, help="<tissue>/nodes")
    p.add_argument("--resource_clean", required=True)
    p.add_argument("--legacy", default="")
    p.add_argument("--min_cells", type=int, default=20)
    p.add_argument("--eps_frac", type=float, default=0.05)
    p.add_argument("--mode", default="paracrine")

    p = sub.add_parser("node-merge", help="merge the per-section statistics of a tissue")
    p.add_argument("--pkl_dir", required=True)
    p.add_argument("--gss_dir", default="")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--min_cells", type=int, default=20)
    p.add_argument("--mode", default="paracrine")

    p = sub.add_parser("gss-mean", help="mean of the per-section spatial channel scores")
    p.add_argument("--gss_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mode", default="paracrine")

    p = sub.add_parser("channel", help="channel-level test with node and role adjustment")
    _trait_args(p); _annot_args(p); _fit_args(p)
    p.add_argument("--score_file", required=True, help="genes x channels score table")
    p.add_argument("--score_name", default="gss", help="label of the score (sub-directory of the output)")
    p.add_argument("--ct_score_file", default="", help="cell-type-mean scores (needed by model M3)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--models", default="M0,M2,M2f,M1f")
    p.add_argument("--role", action="store_true", help="add the per-cell-type role tests")
    p.add_argument("--clean_roles", action="store_true", help="ligand/receptor roles from the cleaned resource")
    p.add_argument("--channels", default="ALL", help="ALL or e.g. 'Ex->Mic,Ast->Mic' (names or codes)")
    p.add_argument("--B", type=int, default=5000, help="null draws for P_sim (0 = skip)")
    p.add_argument("--chunk", type=int, default=250)
    p.add_argument("--kmin", type=int, default=100, help="smallest circular shift, in genes")
    p.add_argument("--no_shift", action="store_true")
    p.add_argument("--ols", action="store_true", help="no whitening (diagnostic)")
    p.add_argument("--magma_table", default="", help="MAGMA gene-property results for the same scores: reports the agreement of M0")

    p = sub.add_parser("pair", help="pair-level genetic tests")
    p.add_argument("--trait", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--data_root", default=os.environ.get("DCMAP_DATA", ""))
    _annot_args(p)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--classes", default="secreted_curated,secreted_omnipath")
    p.add_argument("--det_min", type=float, default=0.05, help="detection rate that makes a gene 'expressed'")
    p.add_argument("--min_sec", type=int, required=True, help="sections in which the pair must be active")
    p.add_argument("--percell", default="", help="existing per-cell table: use its family instead")
    p.add_argument("--homotypic", action="store_true")
    p.add_argument("--sender", default="")
    p.add_argument("--receiver", default="")
    p.add_argument("--drop_regions", default="6:25-34")
    p.add_argument("--min_sep_mb", type=float, default=5.0)
    p.add_argument("--B", type=int, default=20000)
    p.add_argument("--n_strata", type=int, default=1, help=">1: permute within strata of gene degree")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=1)

    p = sub.add_parser("partner", help="partner-shuffle test on cell-type-mean channel scores")
    _trait_args(p); _annot_args(p); _fit_args(p)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--models", default="M0,M1f")
    p.add_argument("--K", type=int, default=1000)
    p.add_argument("--full_resource", action="store_true",
                   help="use the pairs the pkl labels with --mode instead of the cleaned resource")
    p.add_argument("--homotypic", action="store_true")

    p = sub.add_parser("ld-report", help="how the repair of the gene-gene correlation changes it")
    _trait_args(p)
    p.add_argument("--out", required=True)

    p = sub.add_parser("gate", help="summary over traits and the decision rule")
    p.add_argument("--tissue_dir", required=True)
    p.add_argument("--score", default="gss")
    p.add_argument("--target", required=True, help="target trait(s), comma separated")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--top_frac", type=float, default=0.10)
    p.add_argument("--model", default="M1f", help="the adjusted model of the decision rule")
    p.add_argument("--partner_dir", default="partner", help="sub-directory of the partner-shuffle results")
    p.add_argument("--exclude", default="", help="traits that are not part of the panel (e.g. a GWAS used only "
                                                 "for replication): left out of the table and of the ranks")
    p.add_argument("--rule", default="maxT", choices=["maxT", "bh"],
                   help="multiplicity rule within a trait: maxT = family-wise error (P_maxT; Holm for results "
                        "without it), bh = Benjamini-Hochberg q")

    p = sub.add_parser("replicate", help="replication of passing channels in a second tissue")
    p.add_argument("--disc_dir", required=True, help="results/<discovery tissue>")
    p.add_argument("--repl_dir", required=True, help="results/<replication tissue>")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--trait", required=True)
    p.add_argument("--repl_trait", default="", help="trait label in the replication directory when it differs "
                                                    "(a second GWAS of the same disease)")
    p.add_argument("--score", default="gss")
    p.add_argument("--model", default="M1f")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--rule", default="maxT", choices=["maxT", "bh"],
                   help="multiplicity rule within a trait: maxT = family-wise error (P_maxT; Holm for results "
                        "without it), bh = Benjamini-Hochberg q")

    a = ap.parse_args(argv)
    if a.cmd == "resource":
        from .resource import run
    elif a.cmd == "units":
        from .sections import units as run
    elif a.cmd == "node-section":
        from .sections import run_section as run
    elif a.cmd == "node-merge":
        from .sections import merge as run
    elif a.cmd == "gss-mean":
        from .scores import gss_mean as run
    elif a.cmd == "channel":
        from .channel_test import run
    elif a.cmd == "pair":
        from .pair_test import run
    elif a.cmd == "partner":
        from .partner import run
    elif a.cmd == "ld-report":
        from .channel_test import ld_report as run
    elif a.cmd == "gate":
        from .gate import run
    elif a.cmd == "replicate":
        from .gate import replicate as run
    run(a)


if __name__ == "__main__":
    sys.exit(main())
