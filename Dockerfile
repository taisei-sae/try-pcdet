# OpenPCDet environment (CUDA 12.1 / Python 3.10 / PyTorch 2.1.2)
#
#
# Build:
#   docker build --build-arg TORCH_CUDA_ARCH_LIST="8.6" -t openpcdet:cu121 .
#
#   TORCH_CUDA_ARCH_LIST should match the GPU compute capability:
#     RTX 30 series (Ampere) -> 8.6      RTX 40 series (Ada) -> 8.9      A100 -> 8.0
#   Note: RTX 50 series (Blackwell, 12.0) is not supported by this base image.
#
# Run with --shm-size (required; omitting it can cause DataLoader to fail with odd errors):
#   docker run --gpus all -it --rm \
#       --shm-size=16g \
#       -v ~/data/kitti:/workspace/OpenPCDet/data/kitti \
#       -v ~/pcdet-output:/workspace/OpenPCDet/output \
#       openpcdet:cu121

FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ARG TORCH_CUDA_ARCH_LIST="8.6"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}
ENV CUDA_HOME=/usr/local/cuda
ENV FORCE_CUDA=1
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3-pip \
        python3.10-dev \
        git \
        ninja-build \
        build-essential \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -sf /usr/bin/python3.10 /usr/local/bin/python

# setuptools 80 and later removed setup.py develop support, so pin to an older version.
# Upgrading this would cause the final python setup.py develop step to fail.
RUN python -m pip install --no-cache-dir --upgrade pip wheel \
    && python -m pip install --no-cache-dir "setuptools==69.5.1"

RUN python -m pip install --no-cache-dir \
        torch==2.1.2 torchvision==0.16.2 \
        --index-url https://download.pytorch.org/whl/cu121

# Constrain numpy<2 in the same install command; otherwise dependency resolution can upgrade it to 2.x,
# which breaks numba and spconv.
RUN python -m pip install --no-cache-dir \
        "numpy<2" \
        numba \
        llvmlite \
        easydict \
        pyyaml \
        scikit-image \
        tqdm \
        tensorboardX \
        protobuf \
        pyquaternion \
        SharedArray \
        opencv-python-headless \
        kornia==0.6.8 \
        spconv-cu120 \
        rerun-sdk

WORKDIR /workspace
RUN git clone --depth 1 https://github.com/open-mmlab/OpenPCDet.git

WORKDIR /workspace/OpenPCDet
# Do not use requirements.txt (it includes dependencies that often fail to build and breaks the pinned numpy version)
RUN python setup.py develop

# Fail at build time if the environment is broken, since runtime failures are harder to diagnose.
RUN python -c "import numpy; assert numpy.__version__.startswith('1.'), f'numpy has been upgraded to 2.x: {numpy.__version__}'" \
    && python -c "import torch, spconv; print('torch', torch.__version__)" \
    && python -c "from pcdet.ops.iou3d_nms import iou3d_nms_utils; print('cuda ops ok')"

CMD ["/bin/bash"]