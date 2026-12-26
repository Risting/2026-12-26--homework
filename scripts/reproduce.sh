#!/usr/bin/env bash
# Run from a clean copy of code/, with ../KCL/ available.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -e artifacts/results/freeze.json ] && [ ! -f artifacts/runs/W/last.pth ]; then
    replay=$(mktemp -d ../kcl-initial-XXXXXXXX)
    cp -R src scripts env tests splits pyproject.toml "$replay/"
    cd "$replay"
    echo "Replay directory: $PWD"
fi
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PATH="$HOME/.local/bin:$PATH"
if [ ! -x ../.venv/bin/python ]; then
    uv venv --python 3.11.15 ../.venv
    uv pip install --python ../.venv/bin/python -r env/requirements-linux-cu126.txt
fi
export PATH="$PWD/../.venv/bin:$PATH"
uv pip check --python ../.venv/bin/python
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name())'
python -m kcl_mri.index
for seq in T1 T2; do
    python -m kcl_mri.data.prepare --root ../KCL --seq "$seq" --jobs 5
done
KCL_REAL_TEST=1 python -m unittest discover -s tests -v
if grep -q 'review' artifacts/qc/{T1,T2}/summary.csv; then
   echo "Check registration warnings in artifacts/qc before training." >&2
   exit 1
fi
if [ -z "${KCL_VGG16:-}" ] && [ -f ../weights/vgg16-full.pth ]; then
    export KCL_VGG16="$PWD/../weights/vgg16-full.pth"
fi
if [ -n "${KCL_VGG16:-}" ]; then
   sha256sum "$KCL_VGG16" | grep '^397923af'
fi
python -u -m kcl_mri.training.train --stage smoke W A B D T2 C --resume
python -u -m kcl_mri.evaluate all
