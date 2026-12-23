#!/bin/bash
#SBATCH -J planc2_eval_bf
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o /tmp/rishav_jaxcom/runs_planc2/logs/eval_bf_%j.out
#SBATCH -e /tmp/rishav_jaxcom/runs_planc2/logs/eval_bf_%j.out
set -euo pipefail
export JAX_COMPILATION_CACHE_DIR=/tmp/rishav_jaxcom/jaxcache
export TMPDIR=/tmp/rishav_jaxcom/tmp
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.35
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
PY=/tmp/rishav_jaxcom/venv/bin/python
EVAL=/tmp/rishav_jaxcom/runs_planc2/tree/scripts/eval_vs_brutal_fast.py

echo "=== START BRUTAL-FAST EVALS $(date) host=$(hostname) job=$SLURM_JOB_ID ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

for RUN in brutal_1b selfplay_1b; do
  RUN_DIR=/tmp/rishav_jaxcom/runs_planc2/$RUN
  OUT_DIR=$RUN_DIR/eval_bf
  mkdir -p "$OUT_DIR"
  CKPTS=$($PY -c "
import glob, os
d = '$RUN_DIR/ckpt'
files = sorted(glob.glob(os.path.join(d, 'ckpt_upd*.pkl')))
if len(files) > 5:
    idxs = sorted(set(int(round(i*(len(files)-1)/4)) for i in range(5)))
    files = [files[i] for i in idxs]
fin = '$RUN_DIR/final.pkl'
if os.path.exists(fin):
    files.append(fin)
print('\n'.join(files))
")
  for CK in $CKPTS; do
    NAME=$(basename "$CK" .pkl)
    echo "=== Evaluating $RUN/$NAME vs Brutal-Fast ==="
    $PY "$EVAL" \
      --policy ckpt \
      --ckpt "$CK" \
      --preset core_v4_full_fair \
      --seed_base 900000 \
      --n_seeds 32 \
      --batch 32 \
      --chunk 64 \
      --max_steps 20000 \
      --out_json "$OUT_DIR/${NAME}_vs_brutal_fast_64.json"
  done
done

echo "=== ALL BRUTAL-FAST EVALS DONE $(date) ==="
