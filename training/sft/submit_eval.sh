#!/bin/bash
# Queue the evaluations of the three SFT runs (drift-eval/PLAN.md, amendment 1), each after its training job succeeds:
# the behaviour tests (drift-eval/gen.py, then judge.py for all three) and the sealed test (scripts/eval_sealed.sbatch).
# usage: [PREFIX=sft2] bash training/sft/submit_eval.sh <train job s1> <train job s2> <train job s3>
# runs <PREFIX>-xml-s1..3; drift-eval names <PREFIX>_xml_s1..3. Add node options for A100 80 GB nodes via SBATCH_EXTRA.
set -euo pipefail
WORK=${WORK:-/scratch/$USER}
ORDERS_DIR=${ORDERS_DIR:-$WORK/orders-demo}
P=${PREFIX:-sft2}
X=${SBATCH_EXTRA:-}
GENS=()
s=0
for T in "$@"; do
  s=$((s + 1))
  HF=$WORK/sdpo-ckpt/sft/$P-xml-s$s/global_step_80/huggingface
  cd "$ORDERS_DIR/drift-eval"
  g=$(sbatch --parsable --dependency=afterok:$T $X --job-name=drift-gen run.sbatch gen.py --name ${P}_xml_s$s --model "$HF" --format xml)
  GENS+=("$g")
  cd "$ORDERS_DIR"
  test ! -e "outputs/$P-xml-s$s"   # never overwrite
  e=$(sbatch --parsable --dependency=afterok:$T $X scripts/eval_sealed.sbatch "$P-xml-s$s" "$HF" xml_example_pce_spec_rules)
  echo "s$s: train $T -> drift-gen $g, sealed $e"
done
cd "$ORDERS_DIR/drift-eval"
dep=$(IFS=:; echo "${GENS[*]}")
j=$(sbatch --parsable --dependency=afterok:$dep $X --job-name=drift-judge run.sbatch judge.py --names ${P}_xml_s1 ${P}_xml_s2 ${P}_xml_s3)
echo "judge $j after $dep"
