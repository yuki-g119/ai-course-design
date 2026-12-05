# Frozen final evaluation

Models were frozen before final evaluation. No post-test selection or tuning.

| Model | N | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| sst2_bert | 872 | 0.9220 | 0.9220 |
| sst2_gpt2 | 872 | 0.9140 | 0.9139 |
| imdb_bert | 25000 | 0.9220 | 0.9220 |
| imdb_gpt2 | 25000 | 0.9156 | 0.9156 |
| imdb_bert_512 | 25000 | 0.9401 | 0.9401 |
| imdb_gpt2_512 | 25000 | 0.9374 | 0.9374 |
| imdb_bert_headtail256 | 25000 | 0.9382 | 0.9382 |
| imdb_gpt2_headtail256 | 25000 | 0.9357 | 0.9357 |
| sst2_tfidf_lr | 872 | 0.8108 | 0.8100 |
| imdb_tfidf_lr | 25000 | 0.8968 | 0.8968 |

## Inference measurements

GPU numbers use fixed padded lengths, batch sizes 1/16, FP32/BF16, 10 warmups and 30 CUDA-event repeats. End-to-end measurements include tokenization, transfers, inference and CPU probability output (10 repeats). Disk I/O is excluded. Classical baseline measurements run on CPU, separately.

| Model | Length | Precision | Batch | GPU median ms | GPU samples/s | End-to-end median ms |
|---|---:|---|---:|---:|---:|---:|
| sst2_bert | 128 | fp32 | 1 | 9.18 | 102.3 | 11.37 |
| sst2_bert | 128 | fp32 | 16 | 76.09 | 209.3 | 80.93 |
| sst2_bert | 128 | bf16 | 1 | 14.65 | 67.0 | 15.92 |
| sst2_bert | 128 | bf16 | 16 | 30.34 | 522.1 | 33.64 |
| sst2_gpt2 | 128 | fp32 | 1 | 12.64 | 70.7 | 11.36 |
| sst2_gpt2 | 128 | fp32 | 16 | 93.90 | 161.6 | 97.74 |
| sst2_gpt2 | 128 | bf16 | 1 | 16.14 | 60.8 | 20.03 |
| sst2_gpt2 | 128 | bf16 | 16 | 61.00 | 261.3 | 65.71 |
| imdb_bert | 256 | fp32 | 1 | 12.38 | 68.7 | 14.09 |
| imdb_bert | 256 | fp32 | 16 | 175.52 | 89.5 | 197.72 |
| imdb_bert | 256 | bf16 | 1 | 17.38 | 56.8 | 14.63 |
| imdb_bert | 256 | bf16 | 16 | 58.24 | 272.9 | 75.12 |
| imdb_gpt2 | 256 | fp32 | 1 | 14.20 | 67.8 | 16.88 |
| imdb_gpt2 | 256 | fp32 | 16 | 268.33 | 52.8 | 429.35 |
| imdb_gpt2 | 256 | bf16 | 1 | 19.44 | 28.4 | 20.99 |
| imdb_gpt2 | 256 | bf16 | 16 | 122.12 | 128.4 | 132.64 |
| imdb_bert_512 | 512 | fp32 | 1 | 24.22 | 38.8 | 26.57 |
| imdb_bert_512 | 512 | fp32 | 16 | 339.09 | 47.2 | 355.51 |
| imdb_bert_512 | 512 | bf16 | 1 | 11.73 | 79.9 | 15.09 |
| imdb_bert_512 | 512 | bf16 | 16 | 127.60 | 125.3 | 142.99 |
| imdb_gpt2_512 | 512 | fp32 | 1 | 25.96 | 38.4 | 27.82 |
| imdb_gpt2_512 | 512 | fp32 | 16 | 416.31 | 38.4 | 427.31 |
| imdb_gpt2_512 | 512 | bf16 | 1 | 19.47 | 54.2 | 18.98 |
| imdb_gpt2_512 | 512 | bf16 | 16 | 210.70 | 75.0 | 214.45 |
| imdb_bert_headtail256 | 256 | fp32 | 1 | 11.51 | 90.7 | 12.74 |
| imdb_bert_headtail256 | 256 | fp32 | 16 | 155.76 | 102.7 | 168.68 |
| imdb_bert_headtail256 | 256 | bf16 | 1 | 11.00 | 86.4 | 12.71 |
| imdb_bert_headtail256 | 256 | bf16 | 16 | 55.54 | 287.6 | 64.92 |
| imdb_gpt2_headtail256 | 256 | fp32 | 1 | 11.97 | 83.9 | 13.38 |
| imdb_gpt2_headtail256 | 256 | fp32 | 16 | 193.33 | 82.7 | 205.45 |
| imdb_gpt2_headtail256 | 256 | bf16 | 1 | 11.39 | 86.6 | 11.67 |
| imdb_gpt2_headtail256 | 256 | bf16 | 16 | 96.90 | 165.0 | 105.66 |
| sst2_tfidf_lr | — | sklearn default | 1 | nan | nan | 0.30 |
| sst2_tfidf_lr | — | sklearn default | 16 | nan | nan | 0.51 |
| imdb_tfidf_lr | — | sklearn default | 1 | nan | nan | 0.66 |
| imdb_tfidf_lr | — | sklearn default | 16 | nan | nan | 3.35 |

## Explanation boundaries

PCA uses a seed-2026 subset of at most 2000 examples, and is descriptive only. Occlusion samples up to 24 evenly spaced visible word spans and retokenizes after whole-word removal. It can shift positions and truncation boundaries and introduces distribution shift. Attention uses a sampled submatrix of last-layer head-averaged weights without renormalization; attention is not causal explanation. No explanations are used to change the frozen models.

### sst2_bert fixed explanation examples

- sst2:dev.tsv:0: truth 1, prediction 1; largest sampled word-removal changes: 'charming' (+0.000), "'s" (-0.000), 'a' (-0.000).
- sst2:dev.tsv:112: truth 1, prediction 0; largest sampled word-removal changes: 'inept' (-0.963), 'ridiculous' (-0.675), 'hilariously' (+0.032).
### sst2_gpt2 fixed explanation examples

- sst2:dev.tsv:0: truth 1, prediction 1; largest sampled word-removal changes: 'charming' (+0.000), '.' (+0.000), 'affecting' (+0.000).
- sst2:dev.tsv:102: truth 1, prediction 0; largest sampled word-removal changes: 'but' (-0.909), 'distance' (-0.134), 'from' (-0.080).
### imdb_bert_512 fixed explanation examples

- imdb:test/neg/0_2.txt: truth 0, prediction 0; largest sampled word-removal changes: 'characters.' (-0.001), 'did' (-0.001), 'Aside' (-0.001).
- imdb:test/neg/10005_2.txt: truth 0, prediction 1; largest sampled word-removal changes: 'character.' (+0.623), 'and' (+0.570), 'a' (+0.402).
### imdb_gpt2_512 fixed explanation examples

- imdb:test/neg/0_2.txt: truth 0, prediction 0; largest sampled word-removal changes: 'Once' (-0.002), 'Aside' (-0.002), 'The' (-0.001).
- imdb:test/neg/10015_4.txt: truth 0, prediction 1; largest sampled word-removal changes: 'fans.' (+0.018), 'pace' (+0.002), 'Executioner' (+0.001).

Full per-class metrics and confusion counts are in each frozen model folder. Paired errors use the first 12 lexicographically sorted error-union IDs. Lexical negation/contrast flags are screening cues; irony and mixed-sentiment interpretations require manual reading. Final model choices remain those in frozen_manifest.json.
