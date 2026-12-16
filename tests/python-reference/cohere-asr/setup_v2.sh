#!/bin/sh
# Installs the pinned v2 files into the container's own (ephemeral) transformers package.
TF=$(python -c "import transformers,os;print(os.path.dirname(transformers.__file__))")
mkdir -p $TF/models/cohere_asr_v2
cp /v2/*.py $TF/models/cohere_asr_v2/
# The five files in /v2 are modeling_, configuration_, processing_ and feature_extraction_cohere_asr_v2.py plus __init__.py of
# huggingface/transformers at commit 1d95f4f02a6d2dbfbbe5373b8af2325449259d3a, models/cohere_asr_v2/, copied unchanged.
# The image is hartsy-ref:cpu (transformers 5.25.1, torch 2.7.1 CPU); nothing is installed from the network.
