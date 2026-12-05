# Stage 4 ablations

Eight new full-data, three-epoch runs are prespecified in
`configs/task02_sentiment/ablations.yaml`. Each run starts from original
pretrained weights; no core or smoke weights initialize training. Only train
and internal validation roles enter the model. No final evaluation is run.

Runs: BERT/GPT2 IMDB-512; BERT/GPT2 IMDB-headtail256; GPT2 mean pooling on
SST2-128 and IMDB-256; BERT/GPT2 SST2-64. Core checkpoints provide the reference
results. Other hyperparameters and seed remain fixed. This is single-seed
analysis and does not establish statistical significance.

Head-tail uses the first half and last half of the encoded sequence, including
special tokens, without adding a separator. BERT retains CLS/SEP, so a budget
of 256 retains 127 content tokens at each end. GPT2 retains 128 at each end.
Shorter inputs are unchanged. Synthetic tests verify the exact token budget.

Runtime uses BF16, SDPA and fused AdamW. Effective batch is 16. BERT-512 uses
micro 16; GPT2-512 uses micro 8 / accumulation 2 based on a separate memory
probe. Other runs use micro 16 / accumulation 1. No gradient checkpointing.
Microbatch changes can change dropout and numerical trajectory; this is an
engineering limitation of the length comparison, not a bitwise-equivalent run.
Core SST2-BERT also has a documented speed transition; its elapsed time is not
a clean architecture/length speed baseline. All timings include training,
validation and checkpoint I/O, excluding tokenization and initial load.

Run the durable orchestrator:

```powershell
python -m src.task02_sentiment.run_ablations
```

Each experiment has an independent subprocess and log. Failures stop the
pipeline visibly. Completed metrics are skipped when rerun; incomplete runs
resume their own epoch checkpoints. Status is written to
`results/task02_sentiment/metrics/ablation_status.json`.

After training, selected core and 512-token checkpoints are evaluated only on
internal validation, separated into truncated/nontruncated subsets. Shared
256-token strata permit the same examples to be compared across budgets;
512-token strata additionally describe the 512 runs. Subset counts are always
reported. The summary is generated as `STAGE04_RESULTS.md`.

No attention or token-importance claim is made in this stage. Attention is not
causal explanation; future token perturbations require word/subword grouping
and acknowledgement of distribution shift.

## Interruption clarification

The user clarified that the interrupted second epoch of IMDB GPT2-512 coincided with a computer shutdown. Its incomplete pre-restart loss records have been removed at the user's request. The interval must not be interpreted as evidence of model or GPU performance degradation. Completed epoch-1 and post-restart results are retained. Training resumed from epoch 1; gradient checkpointing and validation micro batch 4 were enabled, as recorded in runtime configuration. Elapsed training time excludes discarded partial-epoch work and shutdown downtime.
