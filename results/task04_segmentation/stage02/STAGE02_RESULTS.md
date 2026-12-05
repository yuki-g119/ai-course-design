# Task 4 stage 2 measured engineering results

No formal training; train samples only.

| Model | Width x height | Micro | Peak allocated MiB | Peak reserved MiB | Two-step wall ms |
|---|---|---:|---:|---:|---:|
| unet | 320 x 256 | 2 | 493.7 | 548.0 | 627.9 |
| unet | 320 x 256 | 4 | 651.9 | 708.0 | 207.7 |
| unet | 320 x 256 | 8 | 961.1 | 1008.0 | 265.1 |
| unet | 512 x 384 | 2 | 708.8 | 776.0 | 175.3 |
| unet | 512 x 384 | 4 | 1085.1 | 1130.0 | 301.9 |
| unet | 512 x 384 | 8 | 1835.2 | 1872.0 | 421.2 |
| deeplabv3plus | 320 x 256 | 2 | 540.3 | 614.0 | 259.4 |
| deeplabv3plus | 320 x 256 | 4 | 575.9 | 586.0 | 131.0 |
| deeplabv3plus | 320 x 256 | 8 | 835.1 | 900.0 | 225.7 |
| deeplabv3plus | 512 x 384 | 2 | 624.8 | 668.0 | 156.8 |
| deeplabv3plus | 512 x 384 | 4 | 939.6 | 1012.0 | 199.5 |
| deeplabv3plus | 512 x 384 | 8 | 1565.7 | 1664.0 | 288.9 |

## SAM ViT-B

| Precision | set_image ms | Cached box ms | Cached point ms | Peak allocated MiB | Peak reserved MiB |
|---|---:|---:|---:|---:|---:|
| fp32 | 425.38 | 32.30 | 44.26 | 2857.9 | 3186.0 |
| bf16 | 243.50 | 22.52 | 14.01 | 2429.9 | 3498.0 |

FP32 automatic masks: 9; wall 627.58 ms; allocated 2857.9 MiB; reserved 3186.0 MiB.
FP32/BF16 selected box-mask agreement IoU: 0.938507 (not GT IoU).

All timings are short engineering probes, not warmed throughput benchmarks. SAM set_image includes resize/H2D/encoder; cached predict includes prompt transform/decoder/D2H. Prompt comes from GT on a train example. No semantic quality claim.
