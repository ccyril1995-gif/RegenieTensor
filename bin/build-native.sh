#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python3}"
"$py" -c 'import sys,torch; assert sys.prefix!=sys.base_prefix or hasattr(sys,"real_prefix") or __import__("os").environ.get("CONDA_PREFIX"), "Use a virtual environment"; print(torch.__version__,torch.version.cuda)'
"$py" -m pip install ninja setuptools wheel
"$py" -m pip install --no-build-isolation --no-deps --force-reinstall ./native
"$py" -m pip install .
"$py" -c 'from rt_native import load; print(load("native","cuda"))'
"$py" -m unittest discover -s test -t . -p 'test_native*.py' -v
