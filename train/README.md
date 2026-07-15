# Training (V4 — TP + SP + PP + DP)

Same dataset and optimizer as chapters 1–3. The trainer uses **manual gradient
sync over the data-parallel group** (no `DistributedDataParallel`), and when
`--pipeline-model-parallel-size > 1` it drives training with the **1F1B
pipeline schedule** in `model/pipeline_parallel.py`.

## Layout

| File | What it contains |
| --- | --- |
| `dataset.py` | `PackedTextDataset` — wikitext-2 packed into fixed-length chunks |
| `distributed.py` | Process-group setup (TP/PP/DP), `sync_gradients()`, loss broadcast |
| `trainer.py` | AdamW loop with a single-stage path and a pipeline (1F1B) path |
| `train.py` | CLI entry point |

## Constraints

- `world_size` must be divisible by `tp_size × pp_size`.
- `d_model`, `num_heads`, and `d_ff` must be divisible by the TP size.
- `num_layers` must be divisible by `--pipeline-model-parallel-size`.
- `--num-microbatches` should be `>= pp_size` for good pipeline utilization.
- `--sequence-parallel` requires `--tensor-model-parallel-size > 1`.

## Run locally (single process, pp=1)

```bash
pip install -r requirements.txt
python -m train.train --num-steps 200 --batch-size 8 --seq-len 256
```

## Run on 1 node × 8 GPUs (TP=2, PP=2, DP=2)

```bash
torchrun --standalone --nproc_per_node=8 -m train.train \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 2 \
    --num-microbatches 8 \
    --num-steps 1000 --batch-size 8 --seq-len 256 \
    --num-layers 8
```

**Global batch** = `batch_size × num_microbatches × data_parallel_size`.

## Run on cw-dfw via cog

```bash
cog --pretty submit \
  --repo /Users/shanmugamr/learning/Chapter4-PipelineParallel \
  --cluster-name cw-dfw \
  --run-name transformer-v4-pp \
  --command 'python -m torch.distributed.run --standalone --nproc_per_node=8 -m train.train --tensor-model-parallel-size 2 --pipeline-model-parallel-size 2 --num-microbatches 8 --num-steps 500 --batch-size 8 --seq-len 256 --num-layers 8' \
  --gpus 8 --time 01:00:00 --partition interactive
```

Checkpoints land in `./checkpoints/` — one file per pipeline stage
(`step_N_pp{stage}.pt`), written by the TP/DP-rank-0 process of each stage.
