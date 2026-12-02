#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
OUT=${1:-$HERE/out}
PY=${PYTHON:-python3}
SP=$REPO/spatial
export PYTHONPATH=$REPO PYTHONHASHSEED=0

LR=$REPO/resources/LR_pairs_cellchat_omnipath.tsv
CLASSES=secreted_curated,secreted_omnipath,contact,ecm
ORDER=A,B,C,D
TARGET=TRAIT1
RECEIVER=B
D=$OUT/data
TD=$OUT/results
RC=$TD/resource/lr_pairs_classified.tsv
GWAS="--manifest $D/traits.tsv --raw_map $D/genes_raw_map.tsv --data_root $D"
Z=$D/magma/$TARGET.symbol.genes.out
step() { echo; echo "== $*"; }

step "toy data"
$PY "$HERE/make_toy_data.py" --lr "$LR" --out "$D"
SECTIONS=$(for h in "$D"/h5ad/*.h5ad; do basename "$h" .h5ad; done)
FIRST=$OUT/pkl/inputs_$(echo "$SECTIONS" | head -n 1).pkl

step "1 ligand-receptor resource"
$PY -m dcmap resource --resource "$LR" --out_dir "$TD/resource"

step "2 inputs per section (protein pairs, one radius; coordinates in micrometres x 2 = units of 0.5 um)"
for s in $SECTIONS; do
  $PY "$SP/prepare_inputs.py" --spatial "$D/h5ad/$s.h5ad" --magma "$Z" --lr_db "$LR" --disease $TARGET \
      --ct_order $ORDER --output "$OUT/pkl_all/inputs_$s.pkl"
  $PY "$SP/prep_pkl.py" --src "$OUT/pkl_all/inputs_$s.pkl" --out_dir "$OUT/pkl" --classified "$RC" \
      --classes $CLASSES --factor 2
done

step "3 channel scores per section"
$PY "$SP/make_channels.py" --inputs "$FIRST" --out "$OUT/channels.tsv" --modes paracrine
for s in $SECTIONS; do
  $PY "$SP/channel_gss.py" --inputs "$OUT/pkl/inputs_$s.pkl" --channels "$OUT/channels.tsv" \
      --out "$OUT/gss/gss_spec_$s.tsv"
done

step "4 cell-type statistics and mean channel score"
for s in $SECTIONS; do
  $PY -m dcmap node-section --pkl "$OUT/pkl/inputs_$s.pkl" --out_dir "$TD/nodes" --resource_clean "$RC" \
      --min_cells 20 --mode paracrine
done
$PY -m dcmap node-merge --pkl_dir "$OUT/pkl" --gss_dir "$OUT/gss" --out_dir "$TD/nodes" --min_cells 20 --mode paracrine
$PY -m dcmap gss-mean --gss_dir "$OUT/gss" --out "$TD/scores/gss_mean.tsv" --mode paracrine

step "5 channel test, direction, receiver and sender tests"
for t in TRAIT1 TRAIT2; do
  $PY -m dcmap channel --trait $t $GWAS --nodes_dir "$TD/nodes/merged" --resource_clean "$RC" \
      --score_file "$TD/scores/gss_mean.tsv" --score_name gss --ct_score_file "$TD/nodes/merged/ctscore_full.tsv" \
      --models M0,M2,M2f,M1f,M3 --role --drop_regions 6:25-34 --B ${B:-2000} --mode paracrine --out_dir "$TD/channel"
done

step "6 pair-level genetic test"
for t in TRAIT1 TRAIT2; do
  $PY -m dcmap pair --trait $t --manifest "$D/traits.tsv" --data_root "$D" --nodes_dir "$TD/nodes/merged" \
      --resource_clean "$RC" --classes $CLASSES --det_min 0.02 --min_sec 2 --B ${PAIR_B:-2000} --out_dir "$TD/pair"
done

step "7 partner shuffle"
$PY -m dcmap partner --trait $TARGET $GWAS --nodes_dir "$TD/nodes/merged" --resource_clean "$RC" \
    --full_resource --drop_regions 6:25-34 --K ${K:-200} --mode paracrine --out_dir "$TD/partner"

step "8 summary over traits"
$PY -m dcmap gate --tissue_dir "$TD" --score gss --target $TARGET --partner_dir partner

step "9 communication axis"
$PY "$SP/null1_pairs.py" --pkl_dir "$OUT/pkl" --channels "ALL_TO_HUB:$RECEIVER" --n_null ${N_NULL:-200} \
    --out "$OUT/axes/communication.tsv"

step "10 beyond-niche axis"
BN="--gss_dir $OUT/gss --pkl_dir $OUT/pkl --genes_out $Z --hub $RECEIVER --ct_names $FIRST"
$PY "$SP/beyond_niche_combined.py" draw $BN --n_ctrl ${N_CTRL:-2000} --out "$OUT/axes/bn"
for s in $SECTIONS; do
  $PY "$SP/beyond_niche_combined.py" score $BN --out "$OUT/axes/bn" --samples $s
done
PAIRS=$(awk 'NR > 1 && NR < 5 {printf "%s%s-%s", (n++ ? "," : ""), $1, $2}' "$D/planted_pairs.tsv")
$PY "$SP/niche_perm_fisher.py" --score_dir "$OUT/axes/bn.score" --alpha 0.05 --pairs "$PAIRS" \
    --out "$OUT/axes/beyond_niche"

step "11 beyond-niche axis without receivers within 15 um of a sender-type cell"
cp "$OUT/axes/bn.controls.tsv" "$OUT/axes/bn_contact15.controls.tsv"
cp "$OUT/axes/bn.draw.json" "$OUT/axes/bn_contact15.draw.json"
for s in $SECTIONS; do
  $PY "$SP/score_contact_paired.py" "$SP/beyond_niche_combined.py" "$OUT/axes/bn" score $BN \
      --out "$OUT/axes/bn_contact15" --exclude_contact_um 15 --um_per_unit 0.5 --samples $s
done
$PY "$SP/niche_perm_fisher.py" --score_dir "$OUT/axes/bn_contact15.score" --alpha 0.05 --pairs "$PAIRS" \
    --out "$OUT/axes/beyond_niche_contact15"

echo
echo "done: $OUT"
