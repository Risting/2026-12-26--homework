#!/usr/bin/env bash
# Linux. Use one GPU selected by CUDA_VISIBLE_DEVICES. No package installation.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/../../../src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=${PYTHON:-python3}
"$py" data.py init
case "${1:-help}" in
  check)
    CUDA_VISIBLE_DEVICES="" "$py" check_dynamics.py ;;
  fetch)
    "$py" data.py fetch ;;
  prepare)
    "$py" prep.py
    "$py" geometry_qc.py
    for k in 6 5 2; do "$py" refine.py "$(printf "BUPT%03d" "$k")"; done
    "$py" data.py link
    "$py" geometry_r2.py
    "$py" verify_overlay.py
    "$py" data.py qc ;;
  main1|main2)
    "$py" data.py qc
    if [[ $1 = main1 ]];then
      export RUN_GROUP=group-1
      arms=(W D A M L F)
    else
      export RUN_GROUP=group-2
      arms=(W D M S3 C3 R R3 N)
    fi
    for arm in "${arms[@]}";do "$py" trial.py "$arm" main;done ;;
  coarse)
    "$py" data.py qc
    for i in 0 1 2 3 4;do "$py" coarse.py "$i" 56;done ;;
  extend1|extend2)
    "$py" data.py qc
    if [[ $1 = extend1 ]];then
      "$py" extend_train.py resreg resflow pyr_ind pyr_ar
    else
      "$py" extend_train.py reg flow ddim bridge
    fi ;;
  transfer)
    "$py" data.py qc
    for i in {0..9};do "$py" transfer_r2.py "$i";done
    "$py" check_loo.py ;;
  external)
    export CUDA_VISIBLE_DEVICES=""
    "$py" leiden_eval.py
    "$py" audit_external.py ;;
  validate)
    "$py" compare.py
    "$py" subpixel_check.py
    "$py" audit.py
    "$py" audit_extend.py --final
    "$py" select_val.py
    "$py" select_val.py --full
    "$py" benchmark_val.py
    "$py" audit_sampling.py
    "$py" individual.py M=runs/main/group-2/M C3=runs/main/group-2/C3 S3=runs/main/group-2/S3 R3=runs/main/group-2/R3
    "$py" individual.py reg=runs/extend/reg flow=runs/extend/flow ddim=runs/extend/ddim bridge=runs/extend/bridge resreg=runs/extend/resreg resflow=runs/extend/resflow pyr_ind=runs/extend/pyr_ind pyr_ar=runs/extend/pyr_ar
    "$py" reliability.py
    CUDA_VISIBLE_DEVICES="" "$py" chosen_diagnostics.py
    "$py" final_eval.py pilot ;;
  freeze)
    "$py" final_eval.py lock ;;
  final)
    "$py" final_eval.py predict
    "$py" final_eval.py score
    CUDA_VISIBLE_DEVICES="" "$py" audit_final.py ;;
  *) echo 'Choose check | fetch | prepare | main1 | main2 | coarse | extend1 | extend2 | transfer | validate | external | freeze | final';exit 1;;
esac
