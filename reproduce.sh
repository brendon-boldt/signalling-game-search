#!/usr/bin/env bash

export SGOPT_REPRO_TEST=0

cd $(dirname $0)

echo -e 'This file documents the commands needed to reproduce the experiments and analyses.  While it should be able to run on its own, we recommend running it line-by-line or incrementally commenting things while rerunning the script.  We assume a standard GNU/Linux environment with micromamba installed and CUDA-enabled GPUs.  The XferBench results on the best languages are already present in ./data/xferbench, but if you would like to recompute them; you can `rm data/xferbench/Search*.json`.' | fold -s
read -rp "Press <Enter> to continue."
set -xe

tar xf data.tgz

### Install environments ###
# These are just conda environments, so feel free to use conda; micromamba is
# faster.
micromamba env create -yf env.yml
micromamba env create -yf xferbench/environment.editable.yml

### Download XferBench data ###
pushd xferbench
  micromamba -n xferbench run python xferbench/scripts/wikipedia.py eval
popd


### Run hyperparameter search ###
# In order to run the experiments in parallel, it is necessary to set up a full
# SQL server like Postgres or MySQL.  See
# https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/004_distributed.html
# for details.  Some of the plumbing for this is already setup via environment
# variables specified in sgopt/hpo/util.py:get_storage.

xb_env_dir=$(micromamba info -n xferbench | grep 'env location' | cut -d: -f2 | xargs)
export XFERBENCH_PYTHON_EXE="$xb_env_dir/bin/python"
for cfg in Search1 Search2 Search3 Search4 Search5r Search6e; do
  # Program exits with code 10 if max trials have been reached; don't treat it
  # as an error.
  # TODO uncomment
  micromamba -n sgopt run python -m sgopt.hpo -c $cfg run \
    || [ $? == 10 ]
done

### Compute additional info ###
for cfg in Search4 Search6e; do
  # Generate corpus for best trials
  micromamba -n sgopt run python -m sgopt.hpo -c $cfg generate top 3
done
for cfg in Search4 Search5r; do
  # Compute entropy on larger corpus for every trial
  micromamba -n sgopt run python -m sgopt.hpo -c $cfg compute_entropy_full 1 0
  # Compute answer ranks for every trial
  micromamba -n sgopt run python -m sgopt.hpo -c $cfg compute_quantiles 1 0
done
# Export trial data
micromamba -n sgopt run python -m sgopt.analysis export
if [ $SGOPT_REPRO_TEST == 1 ]; then
  for p in data/hpo/*; do
    ln -fs $(basename $p) $(echo $p | sed 's/TestSearch/Search/')
  done
fi

micromamba -n sgopt run python -m sgopt.synth



### Run XferBench ###
function prettify_corpus_name {
  # Make a prettier file name for XferBench to work with.
  corpus="$(echo $1 | cut -d/ -f-3).jsonl"
  ln -sf $(echo $1 | cut -d/ -f3-) "$corpus"
  echo $corpus
}

if [ $SGOPT_REPRO_TEST == 1 ]; then
  xb_config=ClmReducedTest
else
  xb_config=Clm
fi


for p in $(find corpora -name corpus.jsonl); do
  corpus=$(prettify_corpus_name $p)
  pushd xferbench/
    for run in $(seq 0 2); do
      micromamba -n xferbench run python -m xferbench ../$corpus -c $xb_config --extra-name $run
    done
  popd
done

# Remove .new suffix to use the computed results.
mkdir -p data/xferbench.new
for p in $(find xferbench/save-clm/ -wholename '*Search*/results.json'); do
  newname=$(echo $(basename $(dirname $p)) | cut -d- -f2 | sed 's/_/-/').json
  ln -sf $p data/xferbench.new/$newname
done
if [ $SGOPT_REPRO_TEST == 1 ]; then
  for p in data/xferbench.new/*; do
    ln -fs $(basename $p) $(echo $p | sed 's/TestSearch/Search/')
  done
fi


for p in $(find synth-out/ -name corpus.jsonl); do
  corpus=$(prettify_corpus_name $p)
  pushd xferbench/
    micromamba -n xferbench run python -m xferbench ../$corpus -c $xb_config --danish-only
  popd
done

# Creates ./data/elcc-synth-xb-da.csv.new; remove the .new suffix if you want
# to use it in later analyses.
micromamba -n sgopt run python -m sgopt.analysis synth-df



### Run analyses ###
micromamba -n sgopt run python -m sgopt.analysis paper
# Output is in ./paper-output

echo Finished running reproduction script.
