# Task 5 stage 1 resource audit

Scanned files: 143736. Scan errors: 4.
Complete MNIST copies: 2.
Chosen MNIST root: F:\学习\大二\工业大数据\任务一\data.
Loadable VGG19 checkpoints: 0.
Name-matched style candidates: 0; readable >=256px: 0.

## Course image inventories
- task01_parts: 657 files, 657 readable; modes {'RGBA': 18, 'RGB': 625, 'P': 10, 'L': 4}.
- task03_animals: 1504 files, 1504 readable; modes {'RGB': 1504}.
- task04_backgrounds: 715 files, 715 readable; modes {'RGB': 715}.

## Missing items
- VGG19 pretrained weights
- verified style images

No downloads performed. MNIST can be downloaded with torchvision.datasets.MNIST(root=<configured destination>, download=True).
Style candidates are name matches, not verified artistic-style selections. Content candidates are largest readable images >=256px, not final experimental pairs.
MNIST is verified by IDX magic, exact payload size, sample/label ranges and gzip official MD5 where available. SHA-256 is recorded for each selected file.
Search excludes software/system/virtual-environment directories listed in resource_audit.json; absence claims apply to the recorded scope only.
Output directories in config are intended output locations; MISSING marks unavailable input resources. Stage 2 requires confirmation.

<!-- STAGE02 RESOURCE UPDATE -->

阶段②更新：VGG19 官方权重与两张程序合成 RGB 风格图均已就绪，原审计中的缺失结论为阶段①历史状态。当前状态见 `resource_audit.json` 的 `stage02_assets`，以及 `style_asset_status.json`。两组内容图锁定为齿轮与动物；smoke 已通过，详见 `report/task05_generation/STAGE02.md`。
