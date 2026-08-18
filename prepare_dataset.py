#!/usr/bin/env python3
"""Download and tokenize a HuggingFace dataset into fixed-length training
blocks stored on FlashBlade.

Run this once from a single node (it parallelizes across CPU cores with
--num-proc). Point HF_HOME at FlashBlade first so the raw download also lands
there:

  export HF_HOME=/mnt/flashblade/hf-cache
  python prepare_dataset.py \
      --dataset HuggingFaceFW/fineweb-edu --name sample-10BT \
      --tokenizer Qwen/Qwen2.5-7B --seq-len 4096 \
      --out /mnt/flashblade/datasets/fineweb-edu-4k --num-proc 64

Training then reads the result via datasets.load_from_disk() as memory-mapped
Arrow over NFS — no local staging copies needed on the GPU nodes.
"""

import argparse
from itertools import chain

from datasets import Features, Sequence, Value, load_dataset
from transformers import AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--name", default="sample-10BT",
                   help="Dataset config name; e.g. sample-10BT (~28 GB), "
                        "sample-100BT, sample-350BT, or CC-MAIN-* dumps")
    p.add_argument("--split", default="train")
    p.add_argument("--text-column", default="text")
    p.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--out", required=True, help="Output dir on FlashBlade")
    p.add_argument("--num-proc", type=int, default=32)
    p.add_argument("--max-shard-size", default="2GB",
                   help="Arrow shard size; more shards = more parallel readers")
    return p.parse_args()


def main():
    args = parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos = tok.eos_token_id
    if eos is None:
        raise ValueError(f"{args.tokenizer} has no EOS token")

    print(f"loading {args.dataset} ({args.name}) split={args.split} ...")
    ds = load_dataset(args.dataset, name=args.name, split=args.split)
    print(f"{len(ds):,} documents")

    def tokenize(batch):
        out = tok(batch[args.text_column])
        return {"ids": [ids + [eos] for ids in out["input_ids"]]}

    tokenized = ds.map(
        tokenize,
        batched=True,
        num_proc=args.num_proc,
        remove_columns=ds.column_names,
        desc="tokenize",
    )

    def group(batch):
        concat = list(chain.from_iterable(batch["ids"]))
        usable = len(concat) // args.seq_len * args.seq_len
        return {"input_ids": [concat[i:i + args.seq_len]
                              for i in range(0, usable, args.seq_len)]}

    # int32 halves the on-disk/over-NFS size vs the default int64
    lm = tokenized.map(
        group,
        batched=True,
        num_proc=args.num_proc,
        remove_columns=["ids"],
        features=Features({"input_ids": Sequence(Value("int32"), length=args.seq_len)}),
        desc=f"group into {args.seq_len}-token blocks",
    )

    lm.save_to_disk(args.out, max_shard_size=args.max_shard_size)
    tokens = len(lm) * args.seq_len
    print(f"saved {len(lm):,} sequences ({tokens / 1e9:.2f}B tokens) -> {args.out}")


if __name__ == "__main__":
    main()
