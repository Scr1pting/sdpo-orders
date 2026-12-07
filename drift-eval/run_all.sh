#!/bin/bash
# All 14 model entries in one job, one after another (PLAN.md). usage: sbatch run.sbatch run_all.sh (on an A100 80 GB; see README)
M=${WORK:-/scratch/$USER}/sdpo-ckpt/merged   # merged step-80 models (scripts/eval_checkpoint.sbatch)
set -u
run() { [ -f "outputs/$1/DONE" ] && { echo "$1 done already"; return; }; python gen.py --name "$1" --model "$2" --format "$3" --out outputs || echo "FAILED $1"; }
run base_xml Qwen/Qwen3-4B xml
run base_json Qwen/Qwen3-4B json
for s in 1 2 3; do
  suf=$([ $s = 1 ] && echo "" || echo "-s$((s-1))")
  run sdpo_xml_s$s  "$M/C4b-v9p-ema05${suf}_s80" xml
  run sdpo_json_s$s "$M/C4b-jsonr-ema05${suf}_s80" json
  run grpo_xml_s$s  "$M/grpo-xml${suf}_s80" xml
  run grpo_json_s$s "$M/grpo-json${suf}_s80" json
done
