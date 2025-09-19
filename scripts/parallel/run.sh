#!/bin/bash

rm -f *.gpu.lock

yes '' | head -n4000000 |\
  /nix/store/fnlpan516lrddbp4brypy7b08jry1arv-parallel-20240922/bin/parallel -j4 $(dirname $0)/step.sh
