# Stage 5 frozen final evaluation

Before final scores were inspected, the manifest locked eight neural models
and two TF-IDF logistic baselines, checkpoint/tokenizer SHA-256 hashes,
processed-corpus hashes, selected epochs and internal-validation selection
rationale. Representative models: SST2 BERT/GPT2 at 128; IMDB BERT/GPT2 at 512.
SST2 GPT2's exact validation tie is resolved to the prespecified 128 baseline.
Core IMDB-256 and head-tail-256 models remain efficiency controls. No final
scores can change this selection.

Baselines fit internal train only: TF-IDF uni/bigrams, max 100000 features,
min_df 2, sublinear TF, LogisticRegression C=1, liblinear, max_iter=1000,
seed=2026. They have no test-driven parameter search.

Final evaluation is FP32/SDPA, batch 4. Every model's complete marker protects
its cached prediction file by SHA-256. Failed/incomplete work may resume;
completed model evaluation is reused. SST2 dev has 872 labelled examples;
IMDB test has 25000. Unlabelled SST2 test has 1821 predictions exported as
index/prediction TSV for the frozen representatives, with no local scores.

GPU forward benchmarks use resident inputs, fixed padded native budget,
batch 1/16, FP32/BF16, 10 warmups, 30 CUDA-event timing repetitions.
End-to-end timing includes tokenization, truncation/padding, H2D, forward,
softmax and D2H; 10 repetitions, wall clock with CUDA synchronization.
It excludes disk access. Different native lengths are explicitly labelled.
CPU TF-IDF timings are separate (3 warmups, 20 repetitions).

Error union lists use lexicographically sorted stable IDs and display the
first 12, without selecting favourable examples. Negation/contrast flags
are lexical cues only. Explanations select the first correct and first error
per frozen representative. PCA uses classifier-input features and a seeded
sample of at most 2000 examples; projections are descriptive. Word occlusion
groups subwords via whitespace-word spans, then retokenizes, and can introduce
distribution shift or change truncation boundaries. Attention is a sampled
submatrix of last-layer head means, not a causal explanation.

Artifacts: `results/task02_sentiment/final/` and
`results/task02_sentiment/figures/final/`. Status: `pipeline_status.json`.
Final result summary: `STAGE05_RESULTS.md`. Stage 6 report production is
not part of this pipeline.
