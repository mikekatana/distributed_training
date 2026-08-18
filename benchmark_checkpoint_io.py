#!/usr/bin/env python3
"""Measure checkpoint-style write/read throughput from every rank to
FlashBlade, using the same process topology as training (one writer per GPU
rank, all writing in parallel — the DeepSpeed save_checkpoint pattern).

Run under torchrun, e.g. 4 nodes x 8 ranks:
  torchrun --nnodes 4 --node_rank $NODE_RANK --master_addr $MASTER_ADDR \
      --nproc_per_node 8 benchmark_checkpoint_io.py \
      --dir /mnt/flashblade/checkpoints/iobench --gb 8

Write timing includes fsync. Read-back evicts the client page cache with
posix_fadvise(DONTNEED) first; for fully cache-proof read numbers use a --gb
larger than client RAM or drop caches between phases.
"""

import argparse
import os
import time

import torch.distributed as dist


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dir", required=True, help="Target dir on the FlashBlade mount")
    p.add_argument("--gb", type=float, default=8.0, help="GiB written per rank")
    p.add_argument("--chunk-mb", type=int, default=64)
    p.add_argument("--keep", action="store_true", help="Keep the benchmark files")
    return p.parse_args()


def timed_phase(fn):
    dist.barrier()
    t0 = time.perf_counter()
    fn()
    dist.barrier()
    return time.perf_counter() - t0


def main():
    args = parse_args()
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()

    if rank == 0:
        os.makedirs(args.dir, exist_ok=True)
    dist.barrier()

    path = os.path.join(args.dir, f"rank{rank:05d}.bin")
    chunk = os.urandom(args.chunk_mb * 1024 * 1024)
    total = int(args.gb * 1024 ** 3)

    def write_phase():
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        written = 0
        while written < total:
            written += os.write(fd, chunk)
        os.fsync(fd)
        os.close(fd)

    def evict_cache():
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)

    def read_phase():
        fd = os.open(path, os.O_RDONLY)
        while os.read(fd, len(chunk)):
            pass
        os.close(fd)

    write_s = timed_phase(write_phase)
    evict_cache()
    dist.barrier()
    read_s = timed_phase(read_phase)

    if not args.keep:
        os.unlink(path)  # each rank removes only the file it wrote
    dist.barrier()

    if rank == 0:
        agg_gib = world * args.gb
        print(f"ranks={world} per-rank={args.gb:.0f} GiB total={agg_gib:.0f} GiB")
        print(f"write: {write_s:6.1f}s  ->  {agg_gib / write_s:6.2f} GiB/s aggregate")
        print(f"read : {read_s:6.1f}s  ->  {agg_gib / read_s:6.2f} GiB/s aggregate")
        if not args.keep:
            try:
                os.rmdir(args.dir)  # only if empty — never delete foreign files
            except OSError:
                pass
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
