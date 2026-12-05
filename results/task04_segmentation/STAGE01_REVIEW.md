# Task 4 stage 1 review

audit: exit 0, 29.44 seconds; splits: exit 0, 0.75 seconds.

715 images and 715 semantic labels passed. errors=[]. Mapping remains unconfirmed. No stage 2 execution.

## Class statistics

| ID | Candidate name | RGB | Pixels | Valid pixel % | Image presence | Components (4-connected) | <=16 | <=64 | <=256 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | sky | [128, 180, 255] | 7808618 | 14.5539 | 607 | 2970 | 1246 | 1721 | 2024 |
| 1 | tree | [34, 139, 34] | 7562868 | 14.0959 | 571 | 2940 | 1219 | 1425 | 1698 |
| 2 | road | [128, 128, 128] | 12146873 | 22.6397 | 567 | 1328 | 430 | 520 | 613 |
| 3 | grass | [150, 210, 60] | 3692722 | 6.8826 | 206 | 522 | 78 | 100 | 169 |
| 4 | water | [30, 100, 210] | 2157237 | 4.0207 | 104 | 223 | 31 | 46 | 67 |
| 5 | building | [190, 100, 70] | 12193173 | 22.7260 | 544 | 2415 | 604 | 794 | 1089 |
| 6 | mountain | [150, 110, 170] | 722474 | 1.3466 | 79 | 203 | 26 | 38 | 64 |
| 7 | foreground object | [255, 180, 30] | 7369065 | 13.7347 | 677 | 2658 | 612 | 706 | 1071 |

Unknown -1: 277530 pixels; valid: 53653030 pixels; total: 53930560 pixels. Small-component columns are cumulative thresholds, not disjoint bins.

## Duplicate groups

| IDs | Exact bytes | Differing semantic pixels | Split |
|---|---|---:|---|
| 1000288 / 9000288 | False | not compared | train |
| 1000875 / 9000875 | False | not compared | train |
| 1001184 / 9001184 | False | not compared | train |
| 6000068 / 6000318 | True | 9088 | train |
| 6000117 / 6000324 | True | 6982 | test |
| 6000257 / 6000348 | True | 5734 | train |

Exact image bytes/decoded-pixel duplicates represent the same 3 pairs, not 6 independent groups. Near candidates include those 3 plus 3 additional pairs. No images removed. Different labels for identical images require review, especially the test pair.

## Splits

| Role | Images | Groups | Class image presence (0-7) |
|---|---:|---:|---|
| train | 500 | 495 | [425, 399, 398, 144, 73, 382, 55, 473] |
| validation | 72 | 72 | [62, 57, 57, 21, 10, 54, 8, 68] |
| test | 143 | 142 | [120, 115, 112, 41, 21, 108, 16, 136] |

Whole-image split. Group, byte-hash and decoded-pixel-hash overlap: 0. No missing-class warnings. No verified official split file; this is the fixed local protocol.

## All overlay paths

- [RECOMMENDED] `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class0_0_3000676.png`; unknown=0; components<=64=0.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class0_1_0101463.png`; unknown=0; components<=64=17.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class1_0_9004965.png`; unknown=0; components<=64=0.
- [RECOMMENDED] `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class1_1_5000130.png`; unknown=27; components<=64=35.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class2_0_6000004.png`; unknown=10; components<=64=10.
- [RECOMMENDED] `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class2_1_6000045.png`; unknown=0; components<=64=42.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class3_0_3000299.png`; unknown=0; components<=64=0.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class3_1_3002340.png`; unknown=0; components<=64=0.
- [RECOMMENDED] `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class4_0_0102403.png`; unknown=3; components<=64=0.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class4_1_0004028.png`; unknown=0; components<=64=0.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class5_0_6000031.png`; unknown=0; components<=64=0.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class5_1_2000034.png`; unknown=1; components<=64=0.
- [RECOMMENDED] `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class6_0_6000034.png`; unknown=7; components<=64=3.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class6_1_1100016.png`; unknown=1; components<=64=0.
- [RECOMMENDED] `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class7_0_3001061.png`; unknown=1324; components<=64=1.
- `F:\学习\大三\人工智能\results\task04_segmentation\audit\overlays\class7_1_6000118.png`; unknown=0; components<=64=16.
