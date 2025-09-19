#!/usr/bin/env bash

#SBATCH  --job-name xb
#SBATCH  -p general
#SBATCH  --output "slurm-out/%x-%j-%a.out"
#SBATCH  --error "slurm-out/%x-%j-%a.err"
#SBATCH  --time 0-10
#SBATCH  --gres gpu:1
#SBATCH  --mem 16G
#SBATCH  --exclude babel-4-17

function assert {
  set -e
  var=$1
  if [ -z "$(eval echo \$$var)" ]; then
    echo Error: '"$var"' variable not set.
    exit 2
  fi
  set +e
}

assert config

array_idx=$SLURM_ARRAY_TASK_ID
inputs=(
  $(find corpora/$config -name corpus.jsonl)
)

assert array_idx

export PYTHONPATH=~/xferbench
~/.micromamba/envs/xferbench/bin/python -m xferbench \
  --base-path ~/xferbench/ \
  --save ./misc/xb-save \
  ${inputs[$array_idx]}
