# Distributed LLM Training on NVIDIA Systems with FlashBlade//S over NFS/RDMA

A self-contained reference training job: multi-node causal-LM pretraining on
NVIDIA GPU nodes (DGX-class), with the HuggingFace dataset **and** all
checkpoints living on a Pure Storage FlashBlade//S mounted via **NFSv3 over
RDMA (RoCEv2)**. Supports plain PyTorch DDP and DeepSpeed ZeRO from the same
script, and reports checkpoint-write throughput (GB/s to FlashBlade) directly
in the training log.

- **How to deploy on the nodes:** see [DEPLOYMENT.md](DEPLOYMENT.md)
- **Does DeepSpeed make sense?** see [DEEPSPEED_ASSESSMENT.md](DEEPSPEED_ASSESSMENT.md)
  (short answer: yes for ≥3B-parameter models — required, even — but not for small ones)

## Architecture

```
   GPU nodes (8x GPU each, ConnectX NICs)               FlashBlade //S
  ┌─────────────────────────────────────┐            ┌──────────────────┐
  │ torchrun -> train.py (DDP/DeepSpeed)│  NFSv3 /   │  /training       │
  │   dataset: mmap'd Arrow shards ─────┼──RDMA────► │   hf-cache/      │
  │   checkpoints: 1 shard per rank ────┼──(RoCEv2)─►│   datasets/      │
  │   NCCL gradient traffic ◄──────────►│  port      │   checkpoints/   │
  └───────────────▲─────────────────────┘  20049     └──────────────────┘
                  │ compute fabric (IB / RoCE)
```

Every rank memory-maps the pre-tokenized Arrow dataset straight off the NFS
mount (no local staging), and with DeepSpeed every rank writes its own
checkpoint shard in parallel — the many-concurrent-streams pattern a
scale-out FlashBlade is built for.

## Repository layout

| File | Purpose |
|---|---|
| [train.py](train.py) | Training script; DDP by default, `--deepspeed <cfg>` enables ZeRO. Logs tokens/s, data-wait %, checkpoint GB/s |
| [prepare_dataset.py](prepare_dataset.py) | One-time download + tokenize of a HF dataset into fixed-length int32 blocks on FlashBlade |
| [ds_configs/zero1.json](ds_configs/zero1.json) | ZeRO-1 (shard optimizer states) — default for 7B-class models |
| [ds_configs/zero3.json](ds_configs/zero3.json) | ZeRO-3 (shard everything) — for 30B+ models |
| [launch/torchrun_multinode.sh](launch/torchrun_multinode.sh) | Manual multi-node launcher (run on every node) |
| [launch/slurm_train.sbatch](launch/slurm_train.sbatch) | SLURM/Base Command batch script (c10d rendezvous) |
| [storage/mount_flashblade.sh](storage/mount_flashblade.sh) | NFSv3-over-RDMA mount with verification |
| [benchmark_checkpoint_io.py](benchmark_checkpoint_io.py) | All-ranks-parallel write/read throughput baseline against the mount |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Diagrams of the three launch paths: torchrun, SLURM, Run:ai |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Step-by-step node deployment guide (bare metal / SLURM) |
| [DEEPSPEED_ASSESSMENT.md](DEEPSPEED_ASSESSMENT.md) | DeepSpeed vs DDP vs FSDP2 validation for this scenario |
| [runai/](runai/README-runai.md) | NVIDIA Run:ai (Kubernetes) variant: Dockerfile, RDMA PV/PVC, CLI submit, PyTorchJob YAML |

## Quickstart (condensed — full detail in DEPLOYMENT.md)

```bash
# 1. On every node: mount FlashBlade over RDMA
FB_DATA_VIP=192.0.2.10 FB_EXPORT=/training ./storage/mount_flashblade.sh

# 2. Once, from ONE node: tokenize the dataset onto FlashBlade
export HF_HOME=/mnt/flashblade/hf-cache
python prepare_dataset.py --name sample-10BT \
    --out /mnt/flashblade/datasets/fineweb-edu-4k --num-proc 64

# 3. Optional: storage baseline (same rank topology as training)
torchrun --nproc_per_node 8 benchmark_checkpoint_io.py \
    --dir /mnt/flashblade/checkpoints/iobench --gb 8

# 4. Train — e.g. 4 nodes x 8 GPUs, DeepSpeed ZeRO-1
#    node i: NNODES=4 NODE_RANK=i MASTER_ADDR=node0 ./launch/torchrun_multinode.sh
#    or:     sbatch launch/slurm_train.sbatch
```

## Dataset sizing

`HuggingFaceFW/fineweb-edu` configs (raw parquet → tokenized int32 Arrow at
~4 bytes/token + block-rounding):

| Config | Tokens | Raw parquet | Tokenized (approx.) |
|---|---|---|---|
| `sample-10BT` | 10 B | ~28 GB | ~40 GB |
| `sample-100BT` | 100 B | ~280 GB | ~400 GB |
| `sample-350BT` | 350 B | ~390 GB (fineweb figure) | ~1.4 TB |

Also good: `allenai/c4` en (305 GB raw), `cerebras/SlimPajama-627B` (~895 GB
compressed). Budget roughly 2x the raw size on FlashBlade for raw + tokenized
copies; full FineWeb is 50+ TB if you want to stress capacity.

## Storage layout on FlashBlade

```
/mnt/flashblade/
├── hf-cache/                  HF_HOME: hub downloads + datasets cache.
│                              Write from ONE node only (prepare step);
│                              shared writable caches hit filelock issues.
├── datasets/fineweb-edu-4k/   Pre-tokenized Arrow shards — read-only
│                              at train time, memory-mapped by every rank.
└── checkpoints/<run-name>/    DeepSpeed: step_N/ dir, one shard per rank
                               (~14 bytes/param total). DDP: single .pt.
```

## Operational notes

- **Mount:** `vers=3,proto=rdma,port=20049,nconnect=16,hard` — NFSv3 only over
  RDMA (Purity//FB ≥ 4.3.4); `nconnect=16` is the DGX-validated setting. TCP
  fallback: same with `proto=tcp`. Details and SuperPOD `remoteports` variant
  in [storage/mount_flashblade.sh](storage/mount_flashblade.sh).
- **DataLoader on NFS:** start at `num_workers=8` per GPU, `prefetch_factor=4`,
  `persistent_workers` (train.py defaults). Raise workers while GPU util is low
  and CPUs are idle. Watch the `data_wait=` percentage in the training log —
  that is the storage-bound fraction of step time.
- **HF env:** `HF_HOME` on FlashBlade; `HF_XET_HIGH_PERFORMANCE=1` for fast
  downloads (`HF_HUB_ENABLE_HF_TRANSFER` is deprecated); `HF_HUB_OFFLINE=1`
  once caches are warm. train.py warms the cache from rank 0 only, so cold
  starts don't race 32 ranks against one NFS filelock.
- **DeepSpeed configs:** the JSONs carry only structural settings (ZeRO stage,
  buckets, betas/eps, bf16). Batch sizes, LR, warmup/total steps, and gradient
  clipping are always injected by train.py from its CLI flags — tune those on
  the command line, not in the JSON.
- **Known pitfalls:** thousands of Arrow shards can exhaust `vm.max_map_count`
  (raise it); don't point many nodes' `load_dataset()` at one writable cache —
  prepare once, then treat the dataset dir as read-only.

## References (public)

- Pure KB: FlashBlade//S best practices for GDS / NFS-over-RDMA — support.purestorage.com
- FlashBlade NVIDIA DGX SuperPOD deployment guide (mount string, two data VIPs)
- Pure + NVIDIA reference architectures: AIRI//S (DGX BasePOD), FlashBlade//S500
  DGX SuperPOD (2024), //S500 R2 for GB200/GB300 SuperPODs
- HF datasets on shared filesystems: huggingface.co/docs/datasets/cache
- DeepSpeed: deepspeed.ai / github.com/deepspeedai/DeepSpeed (LF AI & Data)
