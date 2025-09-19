#!/bin/bash

N_GPUS=4

# jitter
sleep 0.$(( $RANDOM % 100))


function get_gpu {
  while true; do
    for idx in $(seq 0 $((N_GPUS - 1))); do
      lockfile=$idx.gpu.lock
      if ! [ -e $lockfile ]; then
        touch $lockfile
        echo $idx
        return
      fi
    done
    sleep 1
  done 
}

gidx=$(get_gpu)
export CUDA_VISIBLE_DEVICES=$gidx
~/.micromamba/envs/sgopt/bin/python -m sgopt.hpo run \
  -c TestVariance \
  -s postgresql://localhost/alpha
rm $gidx.gpu.lock
