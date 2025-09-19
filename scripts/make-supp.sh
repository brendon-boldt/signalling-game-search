#!/usr/bin/env bash

set -x
rm -f {software,data}.tgz
git ls-files --recurse-submodules \
  | grep -v gitmodules \
  | tar caf software.tgz -T-
find data \
  | tar caf data.tgz -T-
