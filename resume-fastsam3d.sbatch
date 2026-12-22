#!/bin/bash
#SBATCH --job-name=fastsam3d-install
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=fastsam3d-install-%j.log

# Submit from the repo root: sbatch resume-fastsam3d.sbatch "$(conda info --base)"
set -e
cd "${SLURM_SUBMIT_DIR:?Submit from the Fast-SAM3D repository root}"
source "${1:?Pass the Conda base directory as the first argument}/etc/profile.d/conda.sh"
conda activate fastsam3d

export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu121"
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"

"$CONDA_PREFIX/bin/python" -m pip install \
  --index-url https://pypi.org/simple --retries 1 --timeout 20 \
  -e '.[inference]' 'numpy==1.26.4' \
  ninja iopath jaxtyping 'rich>=12' \
  'MoGe @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b'

"$CONDA_PREFIX/bin/python" -m pip check
"$CONDA_PREFIX/bin/python" patching/hydra
