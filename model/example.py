"""Sanity check for the TP transformer (single process).

Run from the chapter root:
    python -m model.example
"""

import torch

from . import parallel_state as mpu
from .config import TransformerConfig
from .transformer import Transformer


def main() -> None:
    torch.manual_seed(0)

    config = TransformerConfig(
        vocab_size=1000,
        max_seq_len=64,
        d_model=128,
        num_heads=4,
        num_layers=2,
        d_ff=512,
        dropout=0.1,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
    )
    model = Transformer(config)
    print(f"Model parameters: {model.num_parameters():,}")
    print(f"TP world size: {mpu.get_tensor_model_parallel_world_size()}")
    print(f"Sequence parallel: {mpu.sequence_parallel_is_enabled()}")

    batch, seq_len = 2, 16
    input_ids = torch.randint(1, config.vocab_size, (batch, seq_len))
    attention_mask = torch.ones_like(input_ids)

    logits = model(input_ids, attention_mask=attention_mask)
    print(f"Logits shape: {tuple(logits.shape)}")

    generated = model.generate(input_ids, max_new_tokens=8, top_k=10)
    print(f"Generated shape: {tuple(generated.shape)}")


if __name__ == "__main__":
    main()
