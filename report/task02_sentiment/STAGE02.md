# Stage 2 engineering validation

These small probes are engineering checks only, not formal experiment metrics.
No validation or final-evaluation records are loaded. No accuracy is reported.

Run from repository root:

```powershell
python -m unittest tests.test_task02 -v
$env:HF_HUB_OFFLINE='1'
python -m src.task02_sentiment.smoke
```

The two original pretrained backbones have newly initialized classification
heads. BERT uses its standard pooled-output classifier. GPT-2 uses causal
attention and explicit mask-based last-token pooling, with optional masked
mean pooling. EOS is reused as padding, padding is on the right, and an
attention mask is mandatory. Mean pooling does not make GPT-2 bidirectional.

Tests cover mask pooling, empty-mask rejection, dynamic right padding,
train-only sampling, causal attention, numerical batch/padding invariance,
and save/reload. Real-model comparisons use FP32 eval with atol/rtol 2e-4;
save/reload uses 1e-6.

Memory probes use BF16 autocast, FP32 model parameters, AdamW, eager attention,
gradient checkpointing, disabled cache, and two optimizer steps per case.
Each case resets optimizer state and allocator peak counters. Training texts
are repeated to fill the specified length, making these full-budget stress
inputs rather than additional labelled examples. Reported allocated/reserved
MiB are CUDA allocator peaks, not total board usage or a maximum batch search.
Micro batches 1, 2 and 4 were tested at 128, 256 and 512 tokens for each model.

Separate unmodified training-text checks perform one accumulated optimizer
update using micro batch 4 and accumulation 4 for each dataset/model pair.
Recommended initial formal setting: micro batch 4, accumulation 4, effective
batch 16, BF16, gradient checkpointing. Larger micro batches are untested.
SST-2 uses 128; IMDB 256 and 512 are both feasible candidates. Choose model
quality settings using internal validation in stage 3, not the final sets.

An initial FP16 attempt produced nonfinite gradients. Its failure is retained
in `results/task02_sentiment/smoke/fp16_initial_failure.json`. BF16 support was
checked on the actual RTX 4060 Laptop before the successful rerun. This does
not establish that all FP16 configurations are unusable.

Detailed checks and memory measurements: `results/task02_sentiment/smoke/results.json`.
No full training has been performed, and smoke checkpoints must not be used
as formal initialization: stage 3 reloads the original pretrained backbones.
