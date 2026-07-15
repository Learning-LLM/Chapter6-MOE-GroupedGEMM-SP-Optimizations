# Transformer (V4 — Tensor + Sequence + Pipeline Parallel)

Decoder-only transformer from chapters 1–3, extended with **Megatron-style
pipeline parallelism** on top of tensor/sequence parallelism. Process groups
live in ``parallel_state.py`` (adapted from Megatron-LM).

## Layout

| File | What it contains |
| --- | --- |
| `parallel_state.py` | TP / DP / **PP** process groups and rank helpers |
| `mappings.py` | Autograd-aware TP collectives (scatter, gather, reduce-scatter) |
| `pipeline_parallel.py` | **p2p send/recv + the 1F1B schedule** (new) |
| `tp_layers.py` | `ColumnParallelLinear`, `RowParallelLinear`, `SequenceParallelLayerNorm` |
| `config.py` | `TransformerConfig` (+ `pipeline_model_parallel_size`, `num_layers_per_stage`) |
| `rotary_embedding.py` | RoPE (unchanged) |
| `attention.py` | TP-sharded Q/K/V projections + gather/scatter around attention when SP is on |
| `mlp.py` | Column-parallel fc1, row-parallel fc2 |
| `transformer_block.py` | Pre-norm block using the layers above |
| `transformer.py` | **Stage-aware** model: embedding on first stage, LM head on last |
| `example.py` | Single-process forward sanity check (pp=1) |

## Architecture notes

- **Pipeline parallel** splits the model *by depth*: each stage owns
  `num_layers / pp` contiguous blocks. The first stage embeds tokens; the last
  stage runs the final norm + LM head. Stages exchange hidden states with p2p
  sends/recvs and stream micro-batches via the **1F1B** schedule.
- **Column / row parallel** split the *output* / *input* dim of linear layers
  across the TP group (all-reduce, or reduce-scatter with SP).
- **Sequence parallel** keeps activations `(batch, seq/tp, hidden)` inside each
  block; inter-stage tensors are then `(B, S/tp, D)`.
- **Data parallel** shards the batch across DP groups; gradients are manually
  averaged over the DP group after each step (no `DDP` wrapper).

See `../chapter4.md` for the schedule walk-through and rank layout.

## Install & run

```bash
pip install -r model/requirements.txt
python -m model.example
```
