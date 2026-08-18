#!/usr/bin/env bash
# Multi-node launcher — run this same script on every node with NODE_RANK set.
#
#   node0: NNODES=4 NODE_RANK=0 MASTER_ADDR=node0 ./launch/torchrun_multinode.sh
#   node1: NNODES=4 NODE_RANK=1 MASTER_ADDR=node0 ./launch/torchrun_multinode.sh
#   ...
#
# Extra args are appended to train.py (e.g. --resume).
set -euo pipefail

: "${NNODES:=2}"
: "${NODE_RANK:?set NODE_RANK (0..NNODES-1)}"
: "${MASTER_ADDR:?set MASTER_ADDR to node0's hostname/IP}"
: "${MASTER_PORT:=29500}"
: "${GPUS_PER_NODE:=8}"
: "${FLASHBLADE:=/mnt/flashblade}"

# HuggingFace caches on FlashBlade — shared by all nodes, downloaded once.
export HF_HOME="$FLASHBLADE/hf-cache"
export HF_XET_HIGH_PERFORMANCE=1   # hf_transfer is deprecated; Xet is the fast path
# export HF_HUB_OFFLINE=1          # enable once tokenizer/model caches are warm

# NCCL over the compute fabric (adjust HCA/interface names for your nodes).
export NCCL_IB_HCA="${NCCL_IB_HCA:-mlx5}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-^lo,docker0}"
# export NCCL_DEBUG=INFO

cd "$(dirname "$0")/.."

torchrun \
  --nnodes "$NNODES" \
  --node_rank "$NODE_RANK" \
  --master_addr "$MASTER_ADDR" \
  --master_port "$MASTER_PORT" \
  --nproc_per_node "$GPUS_PER_NODE" \
  train.py \
  --data-path "$FLASHBLADE/datasets/fineweb-edu-4k" \
  --ckpt-dir "$FLASHBLADE/checkpoints" \
  --run-name fb-train-7b \
  --model-name Qwen/Qwen2.5-7B --from-scratch \
  --micro-batch-size 2 --grad-accum 4 \
  --gradient-checkpointing \
  --deepspeed ds_configs/zero1.json \
  "$@"
