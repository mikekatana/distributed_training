#!/usr/bin/env bash
# Submit the distributed training job to NVIDIA Run:ai (CLI v2, Run:ai >= 2.20;
# the legacy `runai submit-dist pytorch` CLI v1 was removed in Run:ai 2.23).
#
# Topology: --workers 3 + the implicit master pod = 4 pods x 8 GPUs = 32 GPUs.
# The master is configured identically to the workers and trains too.
#
# Inside each pod a bare `torchrun train.py` is correct: the Kubeflow PyTorch
# training operator injects PET_NNODES / PET_NODE_RANK / PET_NPROC_PER_NODE
# (=auto -> all visible GPUs) / PET_MASTER_ADDR / PET_MASTER_PORT, which
# torchrun reads as its argument defaults and then re-exports the real
# per-process RANK / LOCAL_RANK / WORLD_SIZE to the training processes.
# (Do NOT use the operator's pod-level WORLD_SIZE/RANK — they count pods.)
set -euo pipefail

PROJECT=${PROJECT:?set PROJECT to your Run:ai project name}
IMAGE=${IMAGE:?set IMAGE, e.g. registry.example.com/fb-train:latest}
NAME=${NAME:=fb-train-7b}
WORKERS=${WORKERS:=3}            # total pods = WORKERS + 1 (master)
GPUS_PER_POD=${GPUS_PER_POD:=8}
PVC=${PVC:=flashblade-training}  # see flashblade-pv-pvc.yaml

runai training pytorch submit "$NAME" \
  -p "$PROJECT" \
  -i "$IMAGE" \
  --workers "$WORKERS" \
  -g "$GPUS_PER_POD" \
  --cpu-core-request 32 \
  --cpu-memory-request 256G \
  --large-shm \
  --existing-pvc "claimname=$PVC,path=/mnt/flashblade" \
  -e HF_HOME=/mnt/flashblade/hf-cache \
  -e HF_XET_HIGH_PERFORMANCE=1 \
  -e NCCL_IB_HCA=mlx5 \
  --clean-pod-policy None \
  --command -- torchrun train.py \
      --data-path /mnt/flashblade/datasets/fineweb-edu-4k \
      --ckpt-dir /mnt/flashblade/checkpoints \
      --run-name "$NAME" \
      --model-name Qwen/Qwen2.5-7B --from-scratch \
      --micro-batch-size 2 --grad-accum 4 \
      --gradient-checkpointing \
      --deepspeed ds_configs/zero1.json

# NCCL over RoCE — pick one, depending on how the cluster is set up:
#  * Secondary RDMA network (NVIDIA Network Operator + RDMA shared device
#    plugin): add e.g.  --extended-resource rdma/rdma_shared_device_eth=1
#    (resource name is cluster-specific) and set NCCL_SOCKET_IFNAME to the
#    secondary interface.
#  * Dedicated training clusters often simply use:  --host-network
#
# --large-shm is required: the default 64 MB /dev/shm in Kubernetes crashes
# PyTorch DataLoader workers.
#
# Follow the job:   runai training list -p $PROJECT
#                   runai training logs $NAME -p $PROJECT
# Resume a killed run by resubmitting this script with:  --resume appended
# to the torchrun command line (checkpoints live on the FlashBlade PVC).
