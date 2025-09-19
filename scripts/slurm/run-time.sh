#!/usr/bin/env bash

#SBATCH  --job-name hpo
#SBATCH  -p general
#SBATCH  --output "slurm-out/%x-%j-%a.out"
#SBATCH  --error "slurm-out/%x-%j-%a.err"
#SBATCH  --time 2:00:00
#SBATCH  --gres gpu:A6000
#SBATCH  --exclude babel-4-17

if [ -z "$config" ]; then
  echo Error: '"config"' variable not set.
  exit 2
fi


~/.micromamba/envs/sgopt/bin/python -m sgopt.hpo \
  -c $config \
  -n ${n_trials-1} \
  run_time
