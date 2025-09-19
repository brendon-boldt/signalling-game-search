#!/usr/bin/env bash

#SBATCH  --job-name sgopt-gen
#SBATCH  -p general
#SBATCH  --output "slurm-out/%x-%j-%a.out"
#SBATCH  --error "slurm-out/%x-%j-%a.err"
#SBATCH  --time 0-6
#SBATCH  --gres gpu:1
#SBATCH  --exclude babel-4-17

function assert {
  set -e
  var=$1
  sh << EOF
  if [ -z "\$$var" ]; then
    echo Error: '"$var"' variable not set.
    exit 2
  fi
EOF
  set +e
}

assert config

~/.micromamba/envs/sgopt/bin/python -m sgopt.hpo \
  -c $config \
  generate rank $SLURM_ARRAY_TASK_ID
