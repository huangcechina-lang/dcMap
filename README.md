# dcMap

dcMap tests whether the genetic association of a trait is enriched in directed cell-cell
communication. It reads a cell-resolved spatial transcriptome and MAGMA gene-level statistics and
works at two levels:

* **Channel** (sender cell type -> receiver cell type). The genetic axis is a gene-property
  regression of the gene statistics on the channel score, conditional on each gene's specificity to
  every cell type and on its ligand or receptor role, with family-wise error control within a trait.
  It also gives the test of a channel against its reverse and the receiver and sender tests.
  The communication axis is the pair-level test below, read per channel.
* **Ligand-receptor pair.** Three axes: the genetic two-end test (both genes associated), the
  communication axis (the pair is co-expressed across linked cells more than matched control
  pairs) and the beyond-niche axis (more than permutations within cell-type-by-niche blocks).

## Requirements

Linux; no GPU or other special hardware is needed. Python 3.10 or 3.11 with the package versions in
`requirements.txt`: the analyses of the paper were run with these versions and Python 3.10 on
CentOS 7, and the example below was also run with Python 3.10 and 3.11 on Ubuntu 24.04. The pinned
numpy has no pre-built package for Python 3.13; there, the example runs with numpy 2.5, pandas 3.0,
scipy 1.18, scikit-learn 1.9, anndata 0.13 and scanpy 1.13. Gene-level statistics come from MAGMA
v1.10 (gene analysis with a reference panel and a gene-location file). No installation is needed
beyond cloning the repository and installing the packages, which takes one to two minutes:

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD PYTHONHASHSEED=0
```

`PYTHONHASHSEED` is fixed so that repeated runs give the same result.

## Example

```bash
bash example/run_example.sh          # writes example/out
```

The script makes a small synthetic dataset (three sections of 3,000 cells with four cell types,
1,200 genes, two traits) and runs every step. It takes two to three minutes on two cores and uses less
than 1 GB of memory. In the toy data, 30 ligand-receptor pairs are expressed on the channel A -> B
and their genes are associated with TRAIT1; TRAIT2 has no association. Expected output with the
versions of `requirements.txt`:

| file under `example/out` | content |
|---|---|
| `results/channel/gss/TRAIT1/channel_test.tsv` | A -> B is the only channel with `P_maxT` and `P_shift` <= 0.05 under model M1f (t = 7.04) |
| `results/channel/gss/TRAIT1/hub_test.tsv` | B is the receiving cell type (`P_iut_holm` = 0.002, M1f) |
| `results/pair/TRAIT1/pair_test.tsv` | 43 of 856 pairs pass the two-end test; none for TRAIT2 |
| `axes/communication.tsv` | 11 pairs with `p_fwer` < 0.05 on A -> B |
| `axes/beyond_niche.real.tsv` | 167 of 1,317 pairs pass on A -> B, including the 30 planted pairs (the count varies slightly with the scikit-learn version) |

The example uses fewer null draws than the analyses of the paper (see *Settings*).

## Input

* **Spatial data.** One `.h5ad` per section with raw counts in `X`, cell types in
  `obs['cell_type']` and cell coordinates in `obsm['spatial']`. Each observation is one segmented
  cell. `prep/` has converters for Stereo-seq cellbin GEF files and for Visium HD (Bin2cell).
* **Gene statistics.** For each trait, the MAGMA gene analysis output: `<trait>.genes.raw`,
  `<trait>.genes.out`, and a copy of `<trait>.genes.out` keyed by gene symbol
  (`prep/entrez_to_symbol.py`).
* **Trait tables.** `traits.tsv` without header, one line per trait:
  `trait<TAB>symbol .genes.out`. `genes_raw_map.tsv` with the columns `trait`, `raw`
  (`.genes.raw`), `sibling_out` (`.genes.out` of the same run) and `status` (`OK`). Relative paths
  are taken from `--data_root`.
* **Ligand-receptor resource.** `resources/LR_pairs_cellchat_omnipath.tsv` (CellChat and OmniPath;
  see `resources/NOTICE.md`).

**Coordinate unit.** Linked cells are cells whose centres are at most 80 coordinate units apart.
`spatial/prep_pkl.py --factor` multiplies the coordinates: use 2 for coordinates in micrometres and
1 for Stereo-seq DNB units (0.5 um), so that the radius is 40 um.

## Workflow

`example/run_example.sh` is the complete workflow; replace the toy inputs with your own.

| step | command | output |
|---|---|---|
| 1 | `python -m dcmap resource` | classes of the ligand-receptor pairs |
| 2 | `spatial/prepare_inputs.py`, `spatial/prep_pkl.py` | `inputs_<section>.pkl` with the protein pairs (secreted, contact, extracellular matrix) at one radius |
| 3 | `spatial/make_channels.py`, `spatial/channel_gss.py` | channel score of every gene per section (`gss_spec_<section>.tsv`) |
| 4 | `python -m dcmap node-section`, `node-merge`, `gss-mean` | cell-type means, detection and specificity; mean channel score |
| 5 | `python -m dcmap channel --role` | `channel_test.tsv` (all models), `hub_test.tsv` (receiver and sender tests) |
| 6 | `python -m dcmap pair` | `pair_test.tsv` (two-end test and pairing tests), `pair_channels.tsv` |
| 7 | `python -m dcmap partner` | `partner_shuffle.tsv` |
| 8 | `python -m dcmap gate` | summary over traits (`trait_summary.tsv`, `hub_summary.tsv`) |
| 9 | `spatial/null1_pairs.py` | communication axis (`T`, `p_fwer` per pair and channel) |
| 10 | `spatial/beyond_niche_combined.py draw`, `score`; `spatial/niche_perm_fisher.py` | beyond-niche axis (`P_fisher`, `passes` per pair and channel) |
| 11 | `spatial/score_contact_paired.py`, `spatial/niche_perm_fisher.py` | beyond-niche axis without receivers within 15 um of a sender-type cell |

`python -m dcmap replicate` compares the passing channels of a discovery set with a replication
set or with a second GWAS of the same trait. Every command lists its options with `-h`.

Use the same `--ct_order` for every section of a tissue, so that a cell type has the same code in
all of them.

## Settings

| setting | paper | example |
|---|---|---|
| pair classes (`--classes`) | `secreted_curated,secreted_omnipath,contact,ecm` | same |
| radius | 80 units of 0.5 um = 40 um | same |
| regions left out (`--drop_regions`) | `6:25-34` (extended MHC, GRCh37) | same |
| null draws of the channel test (`channel --B`) | 20,000 | 2,000 |
| channel models (`--models`) | `M0,M2,M2f,M1f,M3`; M1f is the adjusted model | same |
| detection threshold of the pair family (`pair --det_min`) | 0.02 | same |
| sections in which a pair must be detected (`pair --min_sec`) | set per cohort | 2 of 3 |
| permutations of the pairing tests (`pair --B`) | 20,000 | 2,000 |
| partner shuffles (`partner --K`) | 1,000 | 200 |
| control redraws of the communication axis (`--n_null`) | 1,000 | 200 |
| control pairs of the beyond-niche axis (`draw --n_ctrl`) | 20,000 per channel | 2,000 |
| permutations within blocks (`score --n_perm_e`) | 200 | same |
| level of the beyond-niche axis (`niche_perm_fisher.py --alpha`) | 0.05 | same |
| sections of one donor (`niche_perm_fisher.py --donor_regex`) | combined before donors | one section per donor |

## Reading the results

* `channel_test.tsv`: one row per test and model. Channels are named `<sender code>-><receiver code>`
  (names in `sender`, `receiver`). `t` is the statistic of the coefficient, `P_sim` and `P_shift`
  its two P values, `P_maxT` the family-wise adjusted `P_sim` within the trait and model, and
  `P_fwd_gt_rev` the test of the channel against its reverse. A channel is significant when
  `P_maxT` and `P_shift` of model M1f are both at most 0.05.
* `hub_test.tsv`: per cell type and role, `P_iut_holm` is the Holm-adjusted P value of the receiver
  (or sender) test.
* `pair_test.tsv`: one row per gene pair of the family. `P_two_end` is the larger of the two
  Holm-adjusted gene P values; `sig_two_end` marks `P_two_end` <= 0.05.
* `communication.tsv`: `T` is the median over sections of the studentized pair weight and `p_fwer`
  its P value against the maximum over the pairs of the channel.
* `beyond_niche.real.tsv`: `P_fisher` combines the permutation P values over donors and `passes`
  marks `P_fisher` <= `--alpha`. `beyond_niche.summary.txt` gives the share of control pairs that
  pass the same rule.

## Citation

A manuscript describing dcMap is in preparation; the reference will be added on publication.

## Licence

MIT (`LICENSE`). The ligand-receptor resource in `resources/` combines CellChat and OmniPath records
and keeps their licences; see `resources/NOTICE.md`.
