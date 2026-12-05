# Stage 4 internal-validation ablations

All new runs start from original pretrained weights. No final evaluation.

| Experiment | Baseline | Val Acc | Val Macro-F1 | Delta F1 | Best epoch | Minutes | Allocated MiB | Reserved MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| imdb_bert_512 | imdb_bert | 0.9415 | 0.94148 | +0.01413 | 3 | 29.5 | 4745.4 | 5200.0 |
| imdb_gpt2_512 | imdb_gpt2 | 0.9330 | 0.93301 | +0.01856 | 3 | 85.6 | 5413.8 | 8350.0 |
| imdb_bert_headtail256 | imdb_bert | 0.9383 | 0.93826 | +0.01091 | 3 | 14.2 | 3102.5 | 3248.0 |
| imdb_gpt2_headtail256 | imdb_gpt2 | 0.9314 | 0.93139 | +0.01694 | 3 | 22.7 | 4904.2 | 5182.0 |
| sst2_gpt2_mean128 | sst2_gpt2 | 0.9209 | 0.91970 | -0.00409 | 3 | 19.1 | 2451.9 | 2780.0 |
| imdb_gpt2_mean256 | imdb_gpt2 | 0.9165 | 0.91641 | +0.00196 | 3 | 23.2 | 4904.2 | 5182.0 |
| sst2_bert_64 | sst2_bert | 0.9534 | 0.95281 | -0.00003 | 2 | 16.0 | 1895.7 | 2136.0 |
| sst2_gpt2_64 | sst2_gpt2 | 0.9249 | 0.92379 | +0.00000 | 3 | 17.9 | 2451.9 | 2780.0 |
