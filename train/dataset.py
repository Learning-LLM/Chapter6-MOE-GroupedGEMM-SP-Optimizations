"""Hugging Face wikitext-2 dataset packed into fixed-length token chunks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import AutoTokenizer


@dataclass
class DatasetArgs:
    dataset_name: str = "Salesforce/wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    split: str = "train"
    tokenizer_name: str = "gpt2"
    seq_len: int = 256
    cache_dir: str | None = None


class PackedTextDataset(Dataset):
    """Tokenize a text corpus and pack the stream into contiguous (seq_len+1) chunks.

    Each item is a tuple ``(input_ids, labels)`` where ``labels`` is
    ``input_ids`` shifted by one, suitable for causal LM training.
    """

    def __init__(self, args: DatasetArgs) -> None:
        self.args = args
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_name, cache_dir=args.cache_dir
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        raw = load_dataset(
            args.dataset_name,
            args.dataset_config,
            split=args.split,
            cache_dir=args.cache_dir,
        )

        eos_id = self.tokenizer.eos_token_id
        ids: list[int] = []
        for row in raw:
            text = row["text"]
            if not text.strip():
                continue
            ids.extend(self.tokenizer.encode(text))
            ids.append(eos_id)

        chunk = args.seq_len + 1
        n_chunks = len(ids) // chunk
        if n_chunks == 0:
            raise RuntimeError(
                f"Corpus is too small for seq_len={args.seq_len}; "
                f"have {len(ids)} tokens but need at least {chunk}."
            )
        ids = ids[: n_chunks * chunk]
        self.data = torch.tensor(ids, dtype=torch.long).view(n_chunks, chunk)

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.data[idx]
        input_ids = row[:-1].clone()
        labels = row[1:].clone()
        return input_ids, labels
