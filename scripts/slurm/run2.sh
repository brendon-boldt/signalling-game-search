#!/usr/bin/env bash

#SBATCH  --job-name hpo
#SBATCH  -p general
#SBATCH  --output "slurm-out/%x-%j-%a.out"
#SBATCH  --error "slurm-out/%x-%j-%a.err"
#SBATCH  --time 06:00:00
#SBATCH  --gres gpu:1

set -xe

idx=$SLURM_ARRAY_TASK_ID
idx=$(( $idx % 2 ))
if [[ $idx == "0" ]]; then
  config=Big2aa
else
  config=Big2ab
fi

~/.micromamba/envs/sgopt/bin/python -m sgopt.hpo \
  -c $config \
  -n ${n_trials-1} \
  run
