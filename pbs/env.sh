# Runtime environment for OmicsBridge jobs on the Brahm HPC (PBS Pro).
# GPU nodes: 8x A100-SXM4-40GB, NVIDIA driver 510.47 (max CUDA 11.6). PyTorch cu118 wheels run through
# CUDA 11.x minor-version compatibility; CUDA-12 wheels (the repo's Windows cu126 setup) do not.
export OB_ENV=${OB_ENV:-/ibdc-scratch2/home/IBDCHPCU0159/miniforge3/envs/ob_torch}
export PATH=$OB_ENV/bin:$PATH
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export OMP_NUM_THREADS=${NCPUS:-4} MKL_NUM_THREADS=${NCPUS:-4}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# PBS does not set CUDA_VISIBLE_DEVICES and every GPU of the node is visible: pin the least-used one.
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && command -v nvidia-smi >/dev/null; then
  export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)
fi
echo "[env] host=$(hostname) GPU=${CUDA_VISIBLE_DEVICES:-none} job=${PBS_JOBID:-none} $(date)"
