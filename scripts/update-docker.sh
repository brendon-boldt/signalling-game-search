#!/usr/bin/env bash

git ls-files --recurse-submodules | tar c -OT- | docker cp - sgopt:/app/.
tar caf data.tar.gz data/
docker cp data.tar.gz sgopt:/app
rm data.tar.gz

script='
export PATH=$PATH:/root/.local/bin
export MAMBA_ROOT_PREFIX=/root/micromamba
/app/reproduce.sh
'

docker exec -it sgopt bash -c "$script"
