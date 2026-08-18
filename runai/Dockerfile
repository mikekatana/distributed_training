# Training image for NVIDIA Run:ai — NGC PyTorch base (torch/CUDA/NCCL
# preinstalled) plus the HF stack and DeepSpeed.
#
#   docker build -t <registry>/fb-train:latest -f runai/Dockerfile .
#   docker push <registry>/fb-train:latest
FROM nvcr.io/nvidia/pytorch:26.07-py3

WORKDIR /workspace/fb-train

# torch ships with the base image — install only what's missing so pip
# doesn't try to replace the NGC-optimized build.
RUN pip install --no-cache-dir \
    "transformers>=5.0" \
    "datasets>=4.0" \
    "deepspeed>=0.17.1" \
    hf-xet

COPY train.py prepare_dataset.py benchmark_checkpoint_io.py ./
COPY ds_configs ./ds_configs
