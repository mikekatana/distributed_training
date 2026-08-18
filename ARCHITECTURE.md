# Architecture — the three launch paths

The data plane is identical in all three options: 32 `train.py` processes
(4 × 8 GPUs) exchange gradients over the dedicated compute fabric with NCCL,
memory-map the pre-tokenized Arrow dataset straight off the FlashBlade NFS
mount, and write checkpoints back (one shard per rank with DeepSpeed).
**What differs is the control plane** — who launches the processes, how ranks
find each other, and who restarts the job.

A polished, shareable version of these diagrams exists as an artifact page
(ask Claude for the "Training Launch Paths" artifact link).

## Option 1 — plain PyTorch distributed (bare-metal torchrun)

You are the scheduler: the launcher runs once on every node, ranks meet at a
static rendezvous on node0.

```mermaid
flowchart TB
    OP["operator shell — run once on EVERY node<br/>NNODES=4 NODE_RANK=0..3 MASTER_ADDR=node0<br/>./launch/torchrun_multinode.sh"]
    subgraph NODES["4 GPU nodes × 8 GPUs"]
        direction LR
        N0["node0 — rdzv host :29500<br/>torchrun → 8× train.py"]
        N1["node1<br/>torchrun → 8× train.py"]
        N2["node2<br/>torchrun → 8× train.py"]
        N3["node3<br/>torchrun → 8× train.py"]
        N0 <-->|"NCCL all-reduce · compute fabric (IB/RoCE)"| N1
        N1 <--> N2
        N2 <--> N3
    end
    OP -->|"manual launch · ×4"| N0
    OP --> N1
    OP --> N2
    OP --> N3
    N1 -.->|"static rendezvous → node0:29500"| N0
    N2 -.-> N0
    N3 -.-> N0
    FB[("FlashBlade //S — /training<br/>hf-cache/ · datasets/ · checkpoints/")]
    NODES ==>|"NFSv3 over RDMA · port 20049 · nconnect=16<br/>reads: mmap dataset · writes: one ckpt shard per rank"| FB
```

## Option 2 — SLURM (DGX BasePOD / SuperPOD style)

One `sbatch`; slurmctld allocates the nodes and `srun` gang-starts one
torchrun per node; the c10d rendezvous is keyed by the job id.

```mermaid
flowchart TB
    U["you"] -->|"sbatch launch/slurm_train.sbatch"| CTL["slurmctld<br/>queue · priority · node allocation"]
    CTL -->|"srun — one torchrun per node<br/>(gang start · kill-on-bad-exit)"| N0
    CTL --> N1
    CTL --> N2
    CTL --> N3
    subgraph NODES["4 GPU nodes × 8 GPUs"]
        direction LR
        N0["node0 — rdzv host :29500<br/>torchrun → 8× train.py"]
        N1["node1<br/>torchrun → 8× train.py"]
        N2["node2<br/>torchrun → 8× train.py"]
        N3["node3<br/>torchrun → 8× train.py"]
        N0 <-->|"NCCL all-reduce · compute fabric (IB/RoCE)"| N1
        N1 <--> N2
        N2 <--> N3
    end
    N1 -.->|"c10d rendezvous · rdzv_id=$SLURM_JOB_ID"| N0
    N2 -.-> N0
    N3 -.-> N0
    FB[("FlashBlade //S — /training<br/>hf-cache/ · datasets/ · checkpoints/")]
    NODES ==>|"NFSv3 over RDMA · port 20049 · nconnect=16<br/>reads: mmap dataset · writes: one ckpt shard per rank"| FB
```

## Option 3 — NVIDIA Run:ai (Kubernetes)

One submit; the Run:ai scheduler enforces quota and gang-schedules a Kubeflow
PyTorchJob; the operator's injected `PET_*` env drives a bare `torchrun` in
each pod. Storage arrives as a PVC whose PV carries the RDMA mount options —
kubelet performs the same host-kernel NFS mount as bare metal.

```mermaid
flowchart TB
    U["you"] -->|"runai training pytorch submit … --workers 3 -g 8<br/>or: kubectl apply -f runai/pytorchjob.yaml"| RA["Run:ai control plane + scheduler<br/>quota · gang scheduling · preemption"]
    RA --> OPR["Kubeflow PyTorch training operator"]
    OPR -->|"creates 1 master + 3 worker pods<br/>injects PET_NNODES · PET_NODE_RANK · PET_MASTER_ADDR/PORT"| M
    OPR --> W0
    OPR --> W1
    OPR --> W2
    subgraph PODS["PyTorchJob — 4 pods × 8 GPUs"]
        direction LR
        M["master — rank 0<br/>bare torchrun → 8× train.py"]
        W0["worker-0<br/>bare torchrun → 8× train.py"]
        W1["worker-1<br/>bare torchrun → 8× train.py"]
        W2["worker-2<br/>bare torchrun → 8× train.py"]
        M <-->|"NCCL — secondary RDMA net or hostNetwork"| W0
        W0 <--> W1
        W1 <--> W2
    end
    W0 -.->|"rendezvous → master:23456 (PET_MASTER_*)"| M
    W1 -.-> M
    W2 -.-> M
    PVC["PVC flashblade-training → static PV<br/>mountOptions: vers=3 · proto=rdma · port=20049 · nconnect=16<br/>kubelet mounts in the HOST kernel"]
    PODS --> PVC
    FB[("FlashBlade //S — /training<br/>hf-cache/ · datasets/ · checkpoints/")]
    PVC ==>|"NFSv3 over RDMA"| FB
```

## Choosing between them

| | torchrun (bare metal) | SLURM | Run:ai (Kubernetes) |
|---|---|---|---|
| Submit | run launcher on every node | `sbatch` once | `runai … submit` / `kubectl apply` once |
| Queueing / placement | none — you pick the nodes | partitions, priorities, allocation | quota, gang scheduling, preemption |
| Rank rendezvous | static `MASTER_ADDR:29500` | c10d, `rdzv_id=$SLURM_JOB_ID` | operator-injected `PET_*` → master:23456 |
| On failure | manual restart + `--resume` | requeue/resubmit + `--resume` | operator restarts pods; resubmit + `--resume` |
| Storage attach | mount script / fstab per node | mount script / fstab per node | PVC → static PV with RDMA mountOptions |
| NCCL fabric | native IB/RoCE | native IB/RoCE | secondary RDMA network (Network Operator) or hostNetwork |
| Best for | quick experiments, storage benchmarking | HPC shops, DGX BasePOD/SuperPOD | shared multi-team GPU clusters |

In every option the FlashBlade sees the same I/O profile: many-stream
memory-mapped reads during training and burst-parallel shard writes at every
checkpoint — which is exactly what `benchmark_checkpoint_io.py` measures.
