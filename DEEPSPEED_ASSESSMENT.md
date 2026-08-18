# Does DeepSpeed Make Sense Here? — Assessment

Scenario: multi-node causal-LM training on NVIDIA GPU nodes (80 GB-class
A100/H100), dataset + checkpoints on FlashBlade//S over NFSv3/RDMA.

## Verdict

**Yes — for models from roughly 3B parameters up, some form of ZeRO-style
sharding is not an optimization but a requirement on 80 GB GPUs, and DeepSpeed
is a sound way to get it. For the 7B reference job in this repo, use DeepSpeed
ZeRO-1. For models under ~2B, DeepSpeed adds complexity for no benefit — use
plain DDP.** The honest caveat: PyTorch-native FSDP2 covers the same memory
math and is where ecosystem momentum is in 2026; the choice between them is
detailed below, and this repo's storage-centric goals actually favor DeepSpeed.

## 1. The memory math (why sharding is mandatory)

Mixed-precision Adam training costs **16 bytes/param** before activations:
2 (bf16 weights) + 2 (bf16 grads) + 12 (fp32 master weights + momentum +
variance). Per-GPU footprint by ZeRO stage (N = data-parallel GPUs):

| Stage | Formula | 1.5B (N=8) | 7.6B (N=32) | 70B (N=64) |
|---|---|---|---|---|
| 0 = DDP | 16Ψ | 24 GB ✅ | 122 GB ❌ | 1120 GB ❌ |
| ZeRO-1 (optimizer sharded) | 4Ψ + 12Ψ/N | 8.3 GB ✅ | 33 GB ✅ | 293 GB ❌ |
| ZeRO-2 (+ grads sharded) | 2Ψ + 14Ψ/N | 5.6 GB ✅ | 19 GB ✅ | 155 GB ❌ |
| ZeRO-3 (+ params sharded) | 16Ψ/N | 3.0 GB ✅ | 3.8 GB ✅ | 17.5 GB ✅ |

(Activations come on top — order of 10–30 GB depending on batch/sequence,
reduced by gradient checkpointing.)

Conclusions:
- **≤2B:** everything fits under DDP. DeepSpeed buys nothing; skip it.
- **3–15B:** DDP is mathematically impossible on 80 GB GPUs (7.6B needs
  122 GB/GPU). ZeRO-1 or ZeRO-2 solves it with **zero additional communication
  volume** vs DDP (reduce-scatter + all-gather ≡ one all-reduce, ~2Ψ/step).
- **30B+:** ZeRO-3 (or FSDP FULL_SHARD — same math) is required. It costs
  ~1.5× DDP communication (~3Ψ/step) from parameter all-gathers in
  forward/backward — fine on NVLink + 400G RoCE/IB fabrics, and prefetch
  (`stage3_prefetch_bucket_size`) hides most of it.

Rule of thumb: **use the lowest ZeRO stage that fits** (HF guidance agrees).
That is why this repo defaults to `ds_configs/zero1.json` for the 7B job.

## 2. The storage angle (why DeepSpeed fits this scenario specifically)

Checkpoint of full training state ≈ **14 bytes/param** (2 bf16 weights +
12 fp32 optimizer/master), regardless of stage:

| Model | Checkpoint size | @ 5 GB/s | @ 20 GB/s | @ 60 GB/s |
|---|---|---|---|---|
| 1.5B | ~22 GB | 4 s | 1 s | <1 s |
| 7.6B | ~107 GB | 21 s | 5 s | 2 s |
| 70B | ~980 GB | 196 s | 49 s | 16 s |

- **DeepSpeed saves are per-rank parallel shard writes** — every rank writes
  its own `bf16_zero_pp_rank_N_...optim_states.pt`. 32 ranks = 32 concurrent
  NFS write streams across the mount's 16 RDMA connections per node. That is
  exactly the concurrency profile a scale-out FlashBlade//S absorbs well, and
  it's why `train.py` logs aggregate GB/s on every save.
- **Plain DDP saves from rank 0 only** — one ~91 GB single-stream write for a
  7.6B model (12 bytes/param on this repo's fp32-DDP path: fp32 weights + fp32
  Adam moments; the 14 bytes/param table above is the DeepSpeed bf16 layout).
  Even at a good single-stream rate this is minutes, not seconds, of GPUs
  idling. (Internal-only datapoint: Pure engineering measured
  NFSoRDMA reads at ~76–87 GB/s aggregate on a 16-initiator-port //S test
  cluster; don't quote externally — use the public RA PDFs for customer
  claims, and measure your own array with `benchmark_checkpoint_io.py`.)
- Checkpoint cadence math: at 107 GB every 250 steps, a 20 GB/s array keeps
  checkpoint overhead ~5 s per save. If saves need to vanish entirely, the
  options are DeepSpeed **FastPersist/DeepNVMe** (≥0.17.1, up to ~70% faster
  saves) or `torch.distributed.checkpoint.async_save` (torch ≥2.4) on the
  FSDP path.

## 3. DeepSpeed vs FSDP2 — the real 2026 question

| Dimension | DeepSpeed ZeRO | PyTorch FSDP2 |
|---|---|---|
| Memory/comm math | ZeRO-3 ≡ FULL_SHARD — equivalent | equivalent |
| Maintenance | Active, ~monthly releases (v0.19.3, Jul 2026), Linux Foundation AI & Data since 2025 | Core PyTorch |
| torch.compile | Rough: ZeRO-3 hooks cause graph breaks; open workstream | First-class |
| CPU/NVMe offload | **ZeRO-Offload / ZeRO-Infinity — unmatched** | CPU offload only, less mature |
| Elastic resume | **Universal Checkpointing** (resume at different GPU count/parallelism) | DCP load-time resharding |
| Checkpoint I/O | Per-rank parallel shards, FastPersist | DCP per-rank files + async_save |
| Config surface | Mature JSON + HF Trainer/Accelerate integration | Python API, Accelerate support |
| Launcher | Works fine under torchrun (reads LOCAL_RANK/WORLD_SIZE) | torchrun native |
| Ecosystem direction | Established, MoE strengths | Where new projects are going |

**Choose DeepSpeed when:** you want the drop-in JSON config path (this repo),
need CPU/NVMe offload for models exceeding aggregate GPU memory, need MoE
support, or want Universal Checkpointing for elastic clusters.

**Choose FSDP2 when:** torch.compile speedups are on the roadmap, you're
composing with DTensor tensor-parallel, or you want zero non-PyTorch
dependencies. It pairs with `dcp.async_save` for checkpoints and would work
equally well against FlashBlade (DCP also writes one file per rank).

**What NOT to do on 80 GB nodes:** ZeRO-Offload/Infinity as a "free" upgrade.
Offload is a capacity tool, not a speed tool — it's PCIe-bound and needs
large batches to stay efficient. Use it only when ZeRO-3 across every
available GPU still can't fit the model.

## 4. Recommendation matrix for this repo

| Model on 80 GB GPUs | Engine | Config |
|---|---|---|
| ≤2B (smoke tests) | plain DDP | no `--deepspeed` flag |
| 3–15B (reference: 7B) | **DeepSpeed ZeRO-1** | `ds_configs/zero1.json` |
| 15–30B, or ZeRO-1 OOMs from activations | DeepSpeed ZeRO-2 | copy zero1.json, `"stage": 2` |
| 30B+ | DeepSpeed ZeRO-3 | `ds_configs/zero3.json` |
| Doesn't fit even with ZeRO-3 | ZeRO-3 + offload | add `offload_optimizer`/`offload_param` — accept the throughput hit |

## 5. Pitfalls checked into this repo's design

- **Gradient clipping:** DeepSpeed clips internally from the
  `gradient_clipping` config key — `train.py` deliberately does *not* call
  `clip_grad_norm_` on the DeepSpeed path (doing both is a silent bug).
- **All ranks must call `save_checkpoint`** (each writes its own shard) —
  not just rank 0. `train.py` does this.
- **ZeRO-3 construction:** unless parameters are sharded at build time, every
  rank first materializes the whole model in host RAM (~2 bytes/param/rank in
  bf16 — ~1.1 TB per 8-GPU node for 70B). `train.py` handles this: with a
  stage-3 config it activates transformers' ZeRO-3 mode (`HfDeepSpeedConfig`),
  so both `--from-scratch` and `from_pretrained` builds construct through
  `deepspeed.zero.Init` with sharded parameters. In HF Trainer flows the
  equivalent rule is: create `TrainingArguments` (with the DS config) before
  calling `from_pretrained`.
- **ZeRO-3 checkpoints are shards**, not a loadable model file. Either set
  `stage3_gather_16bit_weights_on_model_save: true` (all-gather at save; we
  leave it `false` to keep saves parallel) or consolidate offline with the
  `zero_to_fp32.py` script DeepSpeed drops into every checkpoint dir.
- **bf16 over fp16:** no loss-scaling machinery, no overflow skips —
  `"bf16": {"enabled": true}` in both configs.

## 6. Bottom line

For this FlashBlade demo the pairing is genuinely synergistic, not just
fashionable: the 7B job *needs* optimizer-state sharding (memory), ZeRO-1
provides it at DDP-equivalent network cost, and DeepSpeed's per-rank
checkpoint shards turn every save into the parallel-write pattern that best
demonstrates — and best utilizes — a scale-out NFS array. Validate the claim
on your hardware: run `benchmark_checkpoint_io.py`, then compare the
`checkpoint ... GB/s aggregate` lines from a DDP run (rank-0 single stream)
against a ZeRO-1 run (all-ranks parallel) on the same array.
