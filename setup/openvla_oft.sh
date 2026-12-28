#!/bin/bash
# OpenVLA-OFT for harness/workers/openvla_oft.py: its environment, its model code, its checkpoint.
# The upstream package pulls in TensorFlow for training data; inference needs six of its files.
#   setup/openvla_oft.sh   -> $ENV, $SRC, $MODEL; 15.9 GB of weights, about 8 GB of packages
set -euo pipefail
ENV=${ENV:-/data/projects/pulak/envs/openvla-oft}
SRC=${SRC:-/data/projects/pulak/src/openvla-oft}
MODEL=${MODEL:-/data/projects/pulak/models/openvla-7b-oft-libero-spatial}
CODE=e4287e94541f459edc4feabc4e181f537cd569a8          # github.com/moojink/openvla-oft
TRANSFORMERS=bc339d9ad707454c0c115970db43c260067c61ab  # its fork: attention in both directions
export UV_HTTP_TIMEOUT=900 UV_CONCURRENT_DOWNLOADS=3 VIRTUAL_ENV=$ENV

if [ ! -d "$ENV" ]; then
  uv venv --python 3.12 "$ENV"
  uv pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.10.0 torchvision
  uv pip install "transformers @ git+https://github.com/moojink/transformers-openvla-oft.git@$TRANSFORMERS" \
    timm==0.9.16 tokenizers==0.19.1 sentencepiece "numpy<2.3" pillow accelerate "huggingface_hub<0.30"
fi

for f in extern/hf/configuration_prismatic extern/hf/modeling_prismatic \
         extern/hf/processing_prismatic training/train_utils vla/constants models/projectors; do
  mkdir -p "$SRC/prismatic/$(dirname $f)"
  curl -sSfL -o "$SRC/prismatic/$f.py" \
    "https://raw.githubusercontent.com/moojink/openvla-oft/$CODE/prismatic/$f.py"
done
# Empty packages: the upstream __init__ files import the training code.
find "$SRC/prismatic" -type d -exec touch {}/__init__.py \;

[ -f "$MODEL/model-00004-of-00004.safetensors" ] ||
  hf download moojink/openvla-7b-oft-finetuned-libero-spatial --local-dir "$MODEL"
