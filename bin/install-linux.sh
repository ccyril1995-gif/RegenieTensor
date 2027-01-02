#!/usr/bin/env bash
# RT_VENV selects an existing environment or the destination for a new one.
# Set TORCH_INDEX and TORCH_VERSION together for a different CUDA build.
set -euo pipefail
cd "$(dirname "$0")/.."
venv=${RT_VENV:-"$PWD/.venv-linux"}
if [ ! -f "$venv/pyvenv.cfg" ]; then
    "${PYTHON:-python3}" -m venv "$venv"
fi
py="$venv/bin/python"
"$py" -c 'import sys; assert sys.prefix!=sys.base_prefix and sys.version_info >= (3,10)'
"$py" -m pip --require-virtualenv install "torch==${TORCH_VERSION:-2.11.0}" --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
"$py" -m pip --require-virtualenv install .
"$py" -m pip check
"$py" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.cuda.get_device_name()); print(torch.eye(2,device="cuda").sum().item())'
"$py" -m unittest discover -s test -t . -v
"$venv/bin/regenie-tensor" --help
