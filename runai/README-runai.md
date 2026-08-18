# Deploying on NVIDIA Run:ai (Kubernetes)

The same training job, submitted through NVIDIA Run:ai instead of
torchrun/SLURM on bare metal. The FlashBlade NFS-over-RDMA mount moves into a
Kubernetes PersistentVolume; everything the pods see (`/mnt/flashblade/...`)
is identical to the bare-metal layout, so `train.py`, the DeepSpeed configs,
and the checkpoint/resume flow are unchanged.

## 1. Prerequisites

| Item | Requirement |
|---|---|
| Run:ai | ≥ 2.20 with CLI v2 (`runai training pytorch submit`); CLI v1 (`runai submit-dist pytorch`) was removed in 2.23 |
| Project | A Run:ai project with quota for the job (default here: 32 GPUs); its namespace is `runai-<project>` |
| GPU stack | NVIDIA GPU Operator on the cluster |
| Networking | NVIDIA Network Operator v24.4+ — required by Run:ai on RDMA-capable clusters, and what provides RDMA to pods for NCCL |
| GPU nodes | Same NFS-over-RDMA prerequisites as bare metal ([../DEPLOYMENT.md](../DEPLOYMENT.md) sections 1–2: ConnectX-5+, MOFED, `rpcrdma`, lossless RoCEv2, MTU 9000) — **kubelet performs the NFS mount in the host kernel**, so the node, not the pod, needs RDMA support |
| Registry | Somewhere to push the training image |

## 2. Storage: FlashBlade PVC with RDMA mount options

Two supported paths:

**A. Static PV/PVC (this repo, simplest):** [flashblade-pv-pvc.yaml](flashblade-pv-pvc.yaml)
creates an in-tree NFS PersistentVolume with
`mountOptions: [vers=3, proto=rdma, port=20049, nconnect=16, hard]` and binds
a `ReadWriteMany` PVC to it in the project namespace. Kubernetes passes PV
mount options to the host mount verbatim (they are not validated), so this
behaves exactly like the bare-metal mount.

```bash
# edit server/path/namespace first
kubectl apply -f runai/flashblade-pv-pvc.yaml
```

**B. Dynamic provisioning via Portworx:** for per-team/per-job FlashBlade
filesystems, use Portworx FlashBlade Direct Access (or PX-CSI) with a
StorageClass carrying `mountOptions: [nfsvers=3, rdma, nconnect=16]` —
mount options pass through to the NFS mount, and `proto=rdma` is an
explicitly documented Portworx example. (PSO is EOL — don't use it.) This is
the pattern in the internal Pure "Run:AI Field Solution Guide".

Two caveats that matter:

- **Don't use the Run:ai "NFS" data-source type** for this — it maps to the
  in-tree NFS pod volume with only server/path fields and cannot express
  `proto=rdma`/`nconnect`. Use a PVC (data-source asset or `--existing-pvc`).
- **NFS transport options are per-server, per-node:** the first mount of a
  given data VIP on a node fixes `proto`/`nconnect` for all pods on that node.
  Keep mountOptions consistent across all PVs/StorageClasses pointing at the
  same VIP, and budget `nodes × ports × nconnect < blades × 1000`.

## 3. Build and push the image

```bash
docker build -t <registry>/fb-train:latest -f runai/Dockerfile .
docker push <registry>/fb-train:latest
```

NGC PyTorch base + transformers/datasets/DeepSpeed; the repo code is baked in
at `/workspace/fb-train`.

## 4. Prepare the dataset (one-off, single-pod CPU job)

Same single-writer rule as bare metal — run once, from one pod:

```bash
runai training submit fb-prepare -p <project> -i <registry>/fb-train:latest \
  --cpu-core-request 64 --cpu-memory-request 256G \
  --existing-pvc claimname=flashblade-training,path=/mnt/flashblade \
  -e HF_HOME=/mnt/flashblade/hf-cache \
  --command -- python prepare_dataset.py \
      --dataset HuggingFaceFW/fineweb-edu --name sample-10BT \
      --tokenizer Qwen/Qwen2.5-7B --seq-len 4096 \
      --out /mnt/flashblade/datasets/fineweb-edu-4k --num-proc 64
```

## 5. Submit the distributed training job

```bash
PROJECT=<project> IMAGE=<registry>/fb-train:latest ./runai/submit.sh
```

What the script does and why (details in [submit.sh](submit.sh)):

- `--workers 3 -g 8` → 3 workers **plus the implicit master** = 4 pods × 8
  GPUs. The master is configured identically and participates in training.
- **Bare `torchrun train.py`** is the correct in-pod launch: Run:ai runs the
  workload as a Kubeflow PyTorchJob, whose operator injects `PET_NNODES`,
  `PET_NODE_RANK`, `PET_NPROC_PER_NODE` (`auto` → all 8 visible GPUs),
  `PET_MASTER_ADDR`/`PET_MASTER_PORT`. torchrun consumes `PET_*` as argument
  defaults and re-exports the true per-process `RANK`/`LOCAL_RANK`/
  `WORLD_SIZE`. The operator's own pod-level `WORLD_SIZE`/`RANK` count *pods*,
  not GPUs — never feed those to training code directly.
- `--large-shm` is mandatory: Kubernetes' default 64 MB `/dev/shm` crashes
  PyTorch DataLoader workers.
- `--existing-pvc claimname=flashblade-training,path=/mnt/flashblade` mounts
  the RDMA-backed PVC at the same path the bare-metal scripts use.

**NCCL over RoCE:** on clusters with the Network Operator's RDMA shared
device plugin, add `--extended-resource rdma/<resource-name>=1` and set
`NCCL_SOCKET_IFNAME` to the secondary network interface; dedicated training
clusters often use `--host-network` instead. Keep the NFS/storage VLAN and
the NCCL east-west fabric on separate interfaces per the FlashBlade GDS best
practices.

## 6. GitOps alternative

[pytorchjob.yaml](pytorchjob.yaml) is the same job as a plain
`kubeflow.org/v1` PyTorchJob handed to the Run:ai scheduler via
`schedulerName: runai-scheduler` + label `runai/queue: <project>`. (The old
`run.ai/v2alpha1` TrainingWorkload/DistributedWorkload CRDs are deprecated
since Run:ai 2.18.)

```bash
kubectl apply -f runai/pytorchjob.yaml
```

## 7. Monitor and resume

```bash
runai training list -p <project>
runai training logs fb-train-7b -p <project>
```

The log lines are the same as bare metal — watch `tokens/s`, `data_wait=`
(storage-bound fraction), and `checkpoint ... GB/s aggregate` (parallel shard
writes to FlashBlade). Checkpoints live on the PVC, so resuming after a kill
or preemption is just resubmitting with `--resume` appended to the torchrun
command; the job fast-forwards the dataloader to the saved position.

## References

- Run:ai distributed training: run-ai-docs.nvidia.com → Workloads → Trainings
  (`runai training pytorch submit` reference, distributed PyTorch tutorial)
- NVIDIA Network Operator (RDMA for pods, GPUDirect RDMA): docs.nvidia.com/networking
- Portworx FlashBlade Direct Access / PX-CSI StorageClass `mountOptions`
- Pure reference architecture: "Boosting Data Scientist Productivity with
  NVIDIA Run:ai" (purestorage.com); AIRI//S DGX BasePOD RA
- Internal (Pure): "Run:AI — Field Solution Guide", ENGSOLN "RUN.AI
  Integration" wiki
