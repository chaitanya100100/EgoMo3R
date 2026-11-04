#!/bin/bash
# SAM 2.1 (hiera-large) checkpoint for the floor/object segmentor.
# The matching hydra config name is configs/sam2.1/sam2.1_hiera_l.yaml, which is
# resolved from inside the installed sam2 package, not from this directory.
set -e
cd "$(dirname "$0")"
wget -nc https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
