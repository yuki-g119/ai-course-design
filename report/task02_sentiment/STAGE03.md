# Stage 3: four full core runs

Configuration: `configs/task02_sentiment/core.yaml`.
SST-2 uses 128 tokens; IMDB uses 256. BERT LR is 2e-5 and GPT-2 LR is 1e-5.
These are prespecified starting points, not searched optima. All runs use three
epochs, AdamW, 10% linear warmup, linear decay, weight decay 0.01 (matrix
parameters only), BF16, micro batch 4, accumulation 4, gradient clipping 1.0,
gradient checkpointing, and original pretrained initialization. Final partial
accumulation groups normalize by actual sample count.

Only saved train/validation roles enter the model. Validation uses FP32 eval.
Checkpoints are selected by strictly improving internal validation Macro-F1.
SST-2 official dev and IMDB official test are not evaluated in stage 3.

```powershell
$env:HF_HUB_OFFLINE='1'
python -m src.task02_sentiment.train
python -m src.task02_sentiment.summarize_core
```

The same training command resumes from the last completed epoch, including
optimizer, scheduler, generator and Torch RNG states. An interrupted partial
epoch is rerun. Completed runs are skipped. Failure tracebacks are retained.
Smoke weights are never used. Weights and resume states are under
`runs/task02_sentiment/core/`; completed metrics are under
`results/task02_sentiment/metrics/`.

Timing includes training, validation and checkpoint I/O, but excludes initial
tokenization and model loading. Peak CUDA allocated/reserved memory is measured
over the actual run, in MiB. Short progress loss is not an experiment metric.

`STAGE03_RESULTS.md` lists completed results and marks missing runs pending.
No stage 4 ablations or final evaluation are authorized by this training step.

## Speed transition during stage 3

After epoch 1 of SST-2 BERT, micro batch was changed from 4 to 16 and accumulation from 4 to 1; effective batch remains 16. SDPA, fused AdamW and no gradient checkpointing are enabled using `python -m src.task02_sentiment.train --fast`. The interrupted partial second epoch is rerun from the epoch-1 optimizer checkpoint. Original config snapshots remain; runtime_config.json and execution_epoch_*.json document the actual implementation. This changes numerical trajectory and is not bitwise equivalent. Failure during fused optimizer CPU step migration is retained and corrected. Timing excludes discarded partial-epoch work, which remains recorded separately. GPT-2 length 512 at micro 16 is near memory capacity and slow; this setting is not recommended for later 512-token experiments.

## Additional utilization probes

SST-2 BERT completed before additional probing. A two-stream synthetic GPT2-128/BERT-256 workload improved 4.60 s sequential to 4.24 s concurrent (1.084x), with 6750 MiB peak reserved; process-level gains were not established, so formal experiments remain sequential. Padding-to-8 gave no consistent gain in short real-train-text probes, so dynamic padding is unchanged. Probe models were discarded; formal remaining runs initialize from original pretrained checkpoints. No held-out examples were used for these probes. Detailed JSON records are under results/task02_sentiment/smoke/.
