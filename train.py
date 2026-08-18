#!/usr/bin/env python3
"""Distributed causal-LM training on NVIDIA GPU nodes with the dataset and
checkpoints on FlashBlade//S (NFS over RDMA).

Always launched with torchrun; passing --deepspeed <config.json> switches the
engine from plain DDP to DeepSpeed ZeRO. Checkpoint saves are timed and
reported as aggregate GB/s so storage behavior is visible in the logs.

Examples:
  # Single node, 8 GPUs, plain DDP (small models)
  torchrun --nproc_per_node 8 train.py \
      --data-path /mnt/flashblade/datasets/fineweb-edu-4k \
      --model-name Qwen/Qwen2.5-1.5B --from-scratch

  # Multi-node DeepSpeed ZeRO-1 (7B-class models) — see launch/ scripts
  torchrun --nnodes 4 --node_rank $NODE_RANK --master_addr $MASTER_ADDR \
      --nproc_per_node 8 train.py \
      --data-path /mnt/flashblade/datasets/fineweb-edu-4k \
      --deepspeed ds_configs/zero1.json

Note: batch sizes, LR, warmup/total steps, and gradient clipping in the
DeepSpeed config are always injected from the CLI flags below — the JSONs
carry only structural settings (ZeRO stage, buckets, betas/eps, bf16).
"""

import argparse
import contextlib
import json
import os
import re
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from datasets import load_from_disk
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-path", required=True,
                   help="Pre-tokenized dataset dir on FlashBlade (output of prepare_dataset.py)")
    p.add_argument("--ckpt-dir", default="/mnt/flashblade/checkpoints",
                   help="Checkpoint root on FlashBlade")
    p.add_argument("--run-name", default="fb-train")
    p.add_argument("--model-name", default="Qwen/Qwen2.5-7B")
    p.add_argument("--from-scratch", action="store_true",
                   help="Random-init from the model's config instead of downloading weights")
    p.add_argument("--deepspeed", default=None, metavar="CONFIG_JSON",
                   help="Path to a DeepSpeed config; enables the DeepSpeed engine")
    p.add_argument("--micro-batch-size", type=int, default=2, help="Per-GPU batch size")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=1000, help="Optimizer steps")
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--save-interval", type=int, default=250, help="Optimizer steps between checkpoints")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=8, help="DataLoader workers per rank")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in --ckpt-dir/--run-name")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def log0(msg):
    if dist.get_rank() == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def dir_size_bytes(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def build_model(args, ds_cfg=None):
    dtype = torch.bfloat16 if args.deepspeed else torch.float32
    hf_ds_cfg = None
    if ds_cfg is not None and ds_cfg.get("zero_optimization", {}).get("stage") == 3:
        # Keeping this object alive switches transformers into ZeRO-3 mode:
        # from_config/from_pretrained then construct through deepspeed.zero.Init
        # with sharded parameters, instead of materializing the full model on
        # every rank (~2 bytes/param/rank in bf16 otherwise).
        from transformers.integrations import HfDeepSpeedConfig
        hf_ds_cfg = HfDeepSpeedConfig(ds_cfg)
    if args.from_scratch:
        config = AutoConfig.from_pretrained(args.model_name)
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return model, hf_ds_cfg


def build_deepspeed_config(args):
    """CLI wins for every injected key; the JSON carries structure only."""
    with open(args.deepspeed) as f:
        cfg = json.load(f)
    cfg["train_micro_batch_size_per_gpu"] = args.micro_batch_size
    cfg["gradient_accumulation_steps"] = args.grad_accum
    cfg["gradient_clipping"] = args.grad_clip
    if "optimizer" in cfg:
        cfg["optimizer"].setdefault("params", {})
        cfg["optimizer"]["params"]["lr"] = args.lr
        cfg["optimizer"]["params"]["weight_decay"] = args.weight_decay
    if "scheduler" in cfg:
        cfg["scheduler"].setdefault("params", {})
        cfg["scheduler"]["params"]["total_num_steps"] = args.max_steps
        cfg["scheduler"]["params"]["warmup_num_steps"] = args.warmup_steps
    return cfg


def save_checkpoint(args, engine, model, optimizer, scheduler, opt_step, micro_step, run_dir):
    """All ranks participate. DeepSpeed writes one shard per rank in parallel —
    exactly the many-writer pattern FlashBlade is built for. Plain DDP saves a
    single file from rank 0 (single-stream write; see DEEPSPEED_ASSESSMENT.md)."""
    dist.barrier()
    t0 = time.perf_counter()
    if engine is not None:
        tag = f"step_{opt_step}"
        engine.save_checkpoint(str(run_dir), tag=tag,
                               client_state={"micro_step": micro_step})
        target = run_dir / tag
    else:
        target = run_dir / f"step_{opt_step}.pt"
        if dist.get_rank() == 0:
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": model.module.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "opt_step": opt_step,
                    "micro_step": micro_step,
                },
                target,
            )
    dist.barrier()
    elapsed = time.perf_counter() - t0
    if dist.get_rank() == 0:
        nbytes = dir_size_bytes(target) if target.is_dir() else target.stat().st_size
        gb = nbytes / 1e9
        log0(f"checkpoint step {opt_step}: {gb:.1f} GB in {elapsed:.1f}s "
             f"-> {gb / elapsed:.2f} GB/s aggregate to {target}")


def load_latest_ddp_checkpoint(run_dir, model, optimizer, scheduler, device, grad_accum):
    ckpts = sorted(
        run_dir.glob("step_*.pt"),
        key=lambda p: int(re.search(r"step_(\d+)", p.name).group(1)),
    )
    if not ckpts:
        return 0, 0
    state = torch.load(ckpts[-1], map_location=device, weights_only=False)
    model.module.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    log0(f"resumed from {ckpts[-1]} at optimizer step {state['opt_step']}")
    return state["opt_step"], state.get("micro_step", state["opt_step"] * grad_accum)


def main():
    args = parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.deepspeed:
        import deepspeed
        deepspeed.init_distributed()
    else:
        dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.manual_seed(args.seed + rank)

    log0(f"world_size={world} model={args.model_name} "
         f"engine={'deepspeed' if args.deepspeed else 'ddp'}")

    # Warm the shared HF cache from one rank only — concurrent first-touch
    # downloads from every rank fight over filelocks on the NFS cache.
    # For large pretrained models, pre-download from one node instead
    # (`hf download <model>`): this barrier times out after ~10 minutes.
    if rank == 0:
        AutoConfig.from_pretrained(args.model_name)
        if not args.from_scratch:
            from huggingface_hub import snapshot_download
            snapshot_download(args.model_name)
    dist.barrier()

    # ---- data: memory-mapped Arrow read straight off the NFS mount ----
    t0 = time.perf_counter()
    ds = load_from_disk(args.data_path)
    ds.set_format("torch", columns=["input_ids"])
    seq_len = len(ds[0]["input_ids"])
    log0(f"dataset: {len(ds):,} sequences x {seq_len} tokens "
         f"({len(ds) * seq_len / 1e9:.1f}B tokens) opened in {time.perf_counter() - t0:.1f}s")

    sampler = DistributedSampler(ds, shuffle=True, drop_last=True, seed=args.seed)
    loader = DataLoader(
        ds,
        batch_size=args.micro_batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
        drop_last=True,
    )

    # ---- model / engine ----
    ds_cfg = build_deepspeed_config(args) if args.deepspeed else None
    model, _hf_ds_cfg = build_model(args, ds_cfg)  # _hf_ds_cfg must stay alive (ZeRO-3)
    n_params = sum(getattr(p, "ds_numel", p.numel()) for p in model.parameters())
    log0(f"parameters: {n_params / 1e9:.2f}B")

    engine = optimizer = scheduler = None
    if args.deepspeed:
        import deepspeed
        log0(f"deepspeed config: {json.dumps(ds_cfg, sort_keys=True)}")
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            config=ds_cfg,
        )
    else:
        model = model.to(device)
        model = DDP(model, device_ids=[local_rank])
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, betas=(0.9, 0.95),
            weight_decay=args.weight_decay, fused=True,
        )
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, args.warmup_steps, args.max_steps
        )

    run_dir = Path(args.ckpt_dir) / args.run_name
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    opt_step = 0
    micro_step = 0
    if args.resume:
        if engine is not None:
            load_path, client_state = engine.load_checkpoint(str(run_dir))
            if load_path is not None:
                opt_step = engine.global_steps
                micro_step = (client_state or {}).get(
                    "micro_step", opt_step * args.grad_accum
                )
                log0(f"resumed from {load_path} at optimizer step {opt_step}")
        else:
            opt_step, micro_step = load_latest_ddp_checkpoint(
                run_dir, model, optimizer, scheduler, device, args.grad_accum
            )

    # ---- training loop ----
    (engine if engine is not None else model).train()
    # Restore the exact data position on resume: DistributedSampler order is
    # deterministic per (seed, epoch), so replay the epoch and skip the
    # already-consumed batches instead of re-training on them.
    batches_per_epoch = max(len(loader), 1)
    epoch = micro_step // batches_per_epoch
    sampler.set_epoch(epoch)
    data_iter = iter(loader)
    skip = micro_step % batches_per_epoch
    if skip:
        log0(f"resume: skipping {skip} consumed batches to restore data order")
        for _ in range(skip):
            next(data_iter)
    data_wait = 0.0
    window_start = time.perf_counter()
    window_micro = 0
    last_loss = 0.0

    while opt_step < args.max_steps:
        t0 = time.perf_counter()
        try:
            batch = next(data_iter)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            data_iter = iter(loader)
            batch = next(data_iter)
        data_wait += time.perf_counter() - t0

        # dataset stores int32 (half the bytes on the wire); models want int64
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        if input_ids.dtype != torch.long:
            input_ids = input_ids.long()

        if engine is not None:
            loss = engine(input_ids=input_ids, labels=input_ids).loss
            engine.backward(loss)
            engine.step()
            micro_step += 1
            stepped = engine.global_steps > opt_step
            if stepped:
                opt_step = engine.global_steps
            last_loss = loss.item()
        else:
            boundary = (micro_step + 1) % args.grad_accum == 0
            sync_ctx = contextlib.nullcontext() if boundary else model.no_sync()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=input_ids, labels=input_ids).loss / args.grad_accum
                loss.backward()
            micro_step += 1
            stepped = boundary
            if boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
            last_loss = loss.item() * args.grad_accum

        window_micro += 1

        if stepped and opt_step % args.log_interval == 0:
            elapsed = time.perf_counter() - window_start
            tokens = window_micro * args.micro_batch_size * seq_len * world
            lr_now = (engine.get_lr()[0] if engine is not None
                      else scheduler.get_last_lr()[0])
            log0(f"step {opt_step}/{args.max_steps} loss={last_loss:.3f} "
                 f"lr={lr_now:.2e} tokens/s={tokens / elapsed:,.0f} "
                 f"data_wait={data_wait / elapsed * 100:.1f}%")
            window_start = time.perf_counter()
            window_micro = 0
            data_wait = 0.0

        if stepped and opt_step % args.save_interval == 0:
            save_checkpoint(args, engine, model, optimizer, scheduler,
                            opt_step, micro_step, run_dir)

    if opt_step % args.save_interval != 0:
        save_checkpoint(args, engine, model, optimizer, scheduler,
                        opt_step, micro_step, run_dir)
    log0("training complete")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
