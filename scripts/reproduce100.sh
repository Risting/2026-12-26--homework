#!/usr/bin/env bash
# Run from a fresh checkout beside KCL/ with an available CUDA GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
# A published checkout contains histories without optimizer states. Keep them intact.
if [ -e artifacts/epoch100/results/freeze.json ] && [ ! -f artifacts/runs/W/last.pth ]; then
    replay=$(mktemp -d ../kcl-replay-XXXXXXXX)
    cp -R src scripts env tests splits pyproject.toml "$replay/"
    cd "$replay"
    echo "Replay directory: $PWD"
fi
export PATH="$HOME/.local/bin:$PATH"
if [ ! -x ../.venv/bin/python ]; then
    uv venv --python 3.11.15 ../.venv
    uv pip install --python ../.venv/bin/python -r env/requirements-linux-cu126.txt
fi
export PATH="$PWD/../.venv/bin:$PATH"
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
uv pip check --python ../.venv/bin/python
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name())'
if [ -z "${KCL_VGG16:-}" ] && [ -s ../weights/vgg16-full.pth ]; then
    export KCL_VGG16="$PWD/../weights/vgg16-full.pth"
fi
if [ -n "${KCL_VGG16:-}" ]; then
    sha256sum "$KCL_VGG16" | grep '^397923af'
fi
python -m kcl_mri.index
for s in T1 T2; do
    python -m kcl_mri.data.prepare --seq "$s" --root ../KCL --out artifacts --jobs 5
done
KCL_REAL_TEST=1 python -m unittest discover -s tests -v
if grep -q 'review' artifacts/qc/{T1,T2}/summary.csv; then
    echo "Review flagged registrations before resuming." >&2
    exit 1
fi
# Prepare the common T1 initialization, the original branch checkpoints and
# the original transfer initialization, then extend all five to exactly 100.
python -u -m kcl_mri.training.train --stage W A B D T2 C --resume
python -u scripts/run100.py
python scripts/check100.py
