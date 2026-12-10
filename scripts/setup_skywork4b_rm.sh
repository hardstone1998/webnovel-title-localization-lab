#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
export UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=10
if [[ ! -d .venv ]]; then
  if [[ -n "${RM_SEED_VENV:-}" ]]; then
    # A separate copy preserves the source environment and its CUDA wheels.
    cp -a --reflink=auto "$RM_SEED_VENV" .venv
  else
    uv python install 3.12
    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
  fi
fi
uv pip install --python .venv/bin/python 'transformers>=4.56.2,<5' 'trl>=0.23.1,<0.24' 'peft>=0.17.1,<0.18' 'accelerate>=1.10.1,<2' 'bitsandbytes>=0.47.0' 'datasets>=4.1.1' 'huggingface_hub>=0.35.3,<1'
uv pip freeze --python .venv/bin/python > requirements.lock.txt
.venv/bin/python -c 'import torch,trl,peft,bitsandbytes,transformers; assert torch.cuda.is_available(); print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())'
.venv/bin/python download_skywork4b.py
.venv/bin/python smoke_skywork4b_rm.py
