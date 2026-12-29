#!/usr/bin/env bash
# Commands are stage-specific so the full pipeline can run with 1 or 2 GPUs.
set -euo pipefail
umask 077
E="$(cd "$(dirname "$0")/.." && pwd)"
R="$(cd "$E/../.." && pwd)"
U="$R/extensions/subject-fidelity"
P="${PYTHON:-python3}"
export PYTHONPATH="$E/code:$U/code:$R/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RUN_GROUP=group-1
export DELIVERY="${DELIVERY:-$E/work/delivery}"
G0="${GPU0:-0}";G1="${GPU1:-1}"
mkdir -p "$E/work"
cd "$E/work"
mkdir -p logs provenance
twice(){
  local task="$1" tag="$2" first second code=0
  if [[ "$G0" = "$G1" ]]; then
    for g in 0 1;do CUDA_VISIBLE_DEVICES="$G0" "$P" "$E/code/$task.py" "$g" >>"logs/$tag$g.log" 2>&1;done
  else
    CUDA_VISIBLE_DEVICES="$G0" "$P" "$E/code/$task.py" 0 >>"logs/${tag}0.log" 2>&1 & first=$!
    CUDA_VISIBLE_DEVICES="$G1" "$P" "$E/code/$task.py" 1 >>"logs/${tag}1.log" 2>&1 & second=$!
    wait "$first" || code=1
    wait "$second" || code=1
    if [[ "$code" != 0 ]];then echo "Check logs/${tag}0.log and logs/${tag}1.log" >&2;return 1;fi
  fi
}
case "${1:-}" in
  prepare)
    test ! -f provenance/locked.json
    git -C "$R" rev-parse HEAD >provenance/commit.txt
    cp "$E/supplement.md" provenance/
    date -u -Iseconds >provenance/supplement_utc.txt
    "$P" "$U/verify.py" |tee logs/verify_reference.log
    "$P" "$E/code/init_kcl.py" "${KCL_CACHE:?Set the absolute path to KCL cache and qc parent}" |tee logs/kcl_cache.log
    bash "$E/code/align.sh" "${BUPT_INPUT:?Set the absolute directory of 40 volumes}" |tee logs/align.log
    "${REG_PYTHON:-$PWD/reg_env/bin/python}" "$E/code/align_aux.py" |tee logs/aux.log
    ;;
  source)
    for k in W M R3;do CUDA_VISIBLE_DEVICES="$G0" "$P" "$U/code/trial.py" "$k" main >>"logs/source_$k.log" 2>&1;done
    ;;
  train)
    test ! -f provenance/frozen_80.json
    if [[ ! -f provenance/locked.json ]];then CUDA_VISIBLE_DEVICES="$G0" "$P" "$E/code/lock.py" |tee logs/lock.log;fi
    if [[ ! -f provenance/residual_locked.json ]];then CUDA_VISIBLE_DEVICES="$G0" "$P" "$E/code/residual.py" lock |tee logs/lock_R9.log;fi
    CUDA_VISIBLE_DEVICES="$G0" "$P" "$E/code/verify_design.py" |tee logs/verify_design.log
    if [[ ! -f provenance/sensitivity.json ]];then "$P" "$E/code/sensitivity.py" plan;fi
    twice train_loo worker
    twice residual residual
    ;;
  evaluate)
    if [[ ! -f provenance/frozen_80.json ]];then "$P" "$E/code/freeze.py" |tee logs/freeze.log;fi
    if [[ ! -f results/inferred.json ]];then twice infer infer; "$P" "$E/code/infer.py" close |tee logs/inferred.log;fi
    if [[ ! -f results/scored.json ]];then "$P" "$E/code/score.py" |tee logs/score.log;fi
    "$P" "$E/code/summarize.py" |tee logs/summary.log
    ;;
  audit)
    twice check_replay replay
    "$P" "$E/code/sensitivity.py" |tee logs/sensitivity.log
    ;;
  graphics)
    for k in figures_pre figures_train figures_results figures_cases background workbook deck export;do
      "$P" "$E/code/$k.py" >"logs/$k.log" 2>&1 || { tail -12 "logs/$k.log"; exit 1; }
    done
    "$P" "$E/code/extra.py" >logs/extra.log 2>&1
    for k in bonus_slide report collections_mri;do
      "$P" "$E/code/$k.py" >"logs/$k.log" 2>&1 || { tail -12 "logs/$k.log";exit 1; }
    done
    target="$DELIVERY/01_汇报与报告"
    bash "$E/code/office.sh" "$target" "$target/北邮补充_3页.pptx" "$target/小组汇报_合并版15页.pptx" "$target/小组汇报_含增强16页.pptx" "$target/双路融合_备选1页.pptx" "$target/北邮多序列实验报告.docx"
    "$P" "$E/code/report_links.py" "$target"
    ;;
  *) echo "Choose prepare | source | train | evaluate | audit | graphics" >&2; exit 2 ;;
esac
