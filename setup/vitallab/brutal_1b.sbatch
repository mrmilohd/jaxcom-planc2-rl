#!/bin/bash
#SBATCH -J planc2_brutal_1b
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 10:00:00
#SBATCH -o /tmp/rishav_jaxcom/runs_planc2/logs/brutal_1b_%j.out
#SBATCH -e /tmp/rishav_jaxcom/runs_planc2/logs/brutal_1b_%j.out
set -euo pipefail
export JAX_COMPILATION_CACHE_DIR=/tmp/rishav_jaxcom/jaxcache
export TMPDIR=/tmp/rishav_jaxcom/tmp
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.35
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
echo "=== START planc2_brutal_1b $(date) host=$(hostname) job=$SLURM_JOB_ID ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
/tmp/rishav_jaxcom/venv/bin/python -u /tmp/rishav_jaxcom/runs_planc2/run_train.py \
  --kind brutal --out-dir /tmp/rishav_jaxcom/runs_planc2/brutal_1b --seed 42
echo "=== FINISHED planc2_brutal_1b $(date) ==="
