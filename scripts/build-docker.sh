#!/usr/bin/env bash

./scripts/make-supp.sh

docker build -t sgopt -f scripts/Dockerfile .
