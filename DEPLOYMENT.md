# Deployment Guide — GPU Node Setup for FlashBlade//S NFS-over-RDMA Training

Step-by-step procedure to take a fresh NVIDIA GPU node (DGX or similar) to a
running multi-node training job with datasets and checkpoints on
FlashBlade//S. Repeat sections 2–5 on **every** node; section 6 runs once.

> Deploying on Kubernetes with **NVIDIA Run:ai** instead? See
> [runai/README-runai.md](runai/README-runai.md). Sections 1–2 of this guide
> (node prerequisites and RoCE verification) still apply to every GPU node —
> kubelet performs the NFS-over-RDMA mount in the host kernel.

## 1. Prerequisites

**FlashBlade side (array admin):**

| Item | Requirement |
|---|---|
| Platform | FlashBlade//S100 / //S200 / //S500 (R2). Gen1 and //E do not support NFSoRDMA |
| Purity//FB | ≥ 4.3.4 (NFSoRDMA); ≥ 4.6.3 recommended (SuperPOD features, per-VIP RDMA control in 4.8.x) |
| Filesystem | NFSv3 enabled — RDMA is **NFSv3 / IPv4 only**, no v4.1 over RDMA |
| Data VIPs | One per client-NIC subnet; two VIPs if you use the SuperPOD `remoteports` mount |

**Node side:**

| Item | Requirement |
|---|---|
| NIC | NVIDIA/Mellanox ConnectX-5 or newer, RoCEv2 reachable to the data VIPs |
| Drivers | MOFED / DOCA-OFED installed (inbox kernel drivers have ECMP source-port issues with FlashBlade) |
| Kernel | ≥ 5.4 (6.8+ recommended); `rpcrdma` module available |
| Topology | Bare metal; **no LACP/bonding** on the RDMA ports; one IP per port, each port on its own VLAN/subnet |
| Fabric | Lossless RoCEv2 end-to-end: PFC + ECN + DCBX, MTU 9000 everywhere |
| GPU stack | Recent NVIDIA driver + Docker/enroot with the NVIDIA container toolkit |

## 2. Network verification (per node)

```bash
# NIC and link
ibdev2netdev                      # e.g. mlx5_0 port 1 ==> enp12s0 (Up)
ip link show enp12s0 | grep 9000  # MTU 9000

# RDMA connectivity to each FlashBlade data VIP (run rping server side
# per Pure Support guidance, then from the node):
rping -c -a <FB_DATA_VIP> -C 4 -v

# RDMA modules
sudo modprobe rpcrdma && lsmod | grep rpcrdma
```

Do not proceed until `rping` succeeds from every client interface to every
data VIP in its matching VLAN.

## 3. Mount FlashBlade (per node)

```bash
FB_DATA_VIP=192.0.2.10 FB_EXPORT=/training ./storage/mount_flashblade.sh
```

The script mounts with `vers=3,proto=rdma,port=20049,nconnect=16,hard`
(rsize/wsize negotiate to 524288) and verifies `proto=rdma` via `nfsstat -m`.

To make it persistent, add to `/etc/fstab`:

```
192.0.2.10:/training  /mnt/flashblade  nfs  vers=3,proto=rdma,port=20049,nconnect=16,hard,_netdev  0 0
```

Sizing rule: `clients × initiator_ports × nconnect` must stay below
`blades × 1000` (RDMA connection cap per blade). For DGX SuperPOD-style
deployments use the two-VIP `remoteports` variant (see the mount script) with
LNMP or the Pure Aggregate Client to spread transports across both NICs.

## 4. Software environment (per node)

Recommended: NGC PyTorch container (torch + CUDA + NCCL preinstalled).

```bash
docker run --rm -it --gpus all --network host --ipc host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /mnt/flashblade:/mnt/flashblade \
  -v $PWD:/workspace/fb-train -w /workspace/fb-train \
  nvcr.io/nvidia/pytorch:26.07-py3 bash

# inside the container: add the HF stack + DeepSpeed
pip install "transformers>=5.0" "datasets>=4.0" "deepspeed>=0.17.1" hf-xet
```

`--network host` matters twice over: torchrun rendezvous/NCCL need it, and the
container reaches the NFS mount through the host. Bare-metal alternative:
`python -m venv` + `pip install -r requirements.txt`.

Recommended kernel setting for large sharded Arrow datasets:

```bash
sudo sysctl -w vm.max_map_count=1048576   # mmap of many shards
```

## 5. Environment variables (per node, set by the launch scripts)

```bash
export HF_HOME=/mnt/flashblade/hf-cache   # hub + datasets caches, shared
export HF_XET_HIGH_PERFORMANCE=1          # fast downloads (hf_transfer is deprecated)
# export HF_HUB_OFFLINE=1                 # once caches are warm
export NCCL_IB_HCA=mlx5                   # adjust to your HCA names
export NCCL_SOCKET_IFNAME=^lo,docker0     # adjust to your mgmt interface
```

## 6. Prepare the dataset (ONCE, from one node)

Writes into the shared cache must come from a single node — concurrent
`load_dataset()`/`map()` writers on one NFS cache directory hit filelock
issues. After this step the dataset directory is read-only for everyone.

```bash
export HF_HOME=/mnt/flashblade/hf-cache
python prepare_dataset.py \
    --dataset HuggingFaceFW/fineweb-edu --name sample-10BT \
    --tokenizer Qwen/Qwen2.5-7B --seq-len 4096 \
    --out /mnt/flashblade/datasets/fineweb-edu-4k --num-proc 64
```

Scale up with `--name sample-100BT` (~400 GB tokenized) or `sample-350BT`
(~1.4 TB) once the pipeline is proven.

## 7. Storage baseline (optional but recommended)

Same process topology as training — one writer per GPU rank:

```bash
torchrun --nproc_per_node 8 benchmark_checkpoint_io.py \
    --dir /mnt/flashblade/checkpoints/iobench --gb 8
```

Record the aggregate write GiB/s; training checkpoint saves should land in the
same range (train.py prints `-> X.XX GB/s aggregate` on every save).

## 8. Launch training

**Smoke test — single node, small model, plain DDP:**

```bash
torchrun --nproc_per_node 8 train.py \
    --data-path /mnt/flashblade/datasets/fineweb-edu-4k \
    --model-name Qwen/Qwen2.5-1.5B --from-scratch \
    --micro-batch-size 2 --max-steps 50 --save-interval 25
```

**Multi-node, DeepSpeed ZeRO-1 (7B) — manual:**

```bash
# node0:  NNODES=4 NODE_RANK=0 MASTER_ADDR=node0 ./launch/torchrun_multinode.sh
# node1:  NNODES=4 NODE_RANK=1 MASTER_ADDR=node0 ./launch/torchrun_multinode.sh
# node2/3: same with NODE_RANK=2/3
```

**Multi-node via SLURM / Base Command:**

```bash
sbatch launch/slurm_train.sbatch
```

**Resume after interruption** (reads the latest checkpoint from FlashBlade):

```bash
NNODES=4 NODE_RANK=$i MASTER_ADDR=node0 ./launch/torchrun_multinode.sh --resume
```

## 9. What to watch in the log

```
[12:01:07] step 250/1000 loss=6.213 lr=2.85e-04 tokens/s=1,244,160 data_wait=1.8%
[12:01:31] checkpoint step 250: 106.7 GB in 9.8s -> 10.89 GB/s aggregate to ...
```

- `tokens/s` — global training throughput.
- `data_wait` — % of wall time blocked on the DataLoader. Persistently high
  (>5–10%) means the input path is the bottleneck: raise `--num-workers`,
  check the mount is actually RDMA, check client CPU.
- `checkpoint ... GB/s aggregate` — end-to-end write throughput to FlashBlade
  (all ranks in parallel under DeepSpeed). Compare against the section-7
  baseline.

## 10. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| Mount succeeds but `nfsstat -m` shows `proto=tcp` | `rpcrdma` not loaded, wrong VIP (RDMA not enabled on it), or client fell back — remount and check `dmesg` |
| `mount.nfs: an incorrect mount option was specified` | Kernel NFS client lacks RDMA support — install MOFED / newer kernel |
| NCCL init hangs across nodes | `NCCL_SOCKET_IFNAME` picking the wrong interface; firewall on `MASTER_PORT`; set `NCCL_DEBUG=INFO` |
| `OSError: Memory mapping file failed: Cannot allocate memory` | Too many Arrow shards for `vm.max_map_count` — raise it (section 4) |
| `PermissionError` on `.lock` files in the HF cache | Multiple users/nodes writing one shared cache — prepare data from one node/user, then read-only |
| First step extremely slow | Cold page cache over NFS + CUDA graph/kernel warmup — expected; judge from steady-state steps |
| Long pause right after `world_size=...` on first run | Rank 0 is warming the shared HF cache (config/weights download). For large pretrained models pre-download from one node (`hf download <model>`) and set `HF_HUB_OFFLINE=1` — the startup barrier times out after ~10 min |
| Checkpoint GB/s far below benchmark baseline | DDP mode writes from rank 0 only (single stream) — expected; use DeepSpeed for parallel shard writes, see DEEPSPEED_ASSESSMENT.md |
