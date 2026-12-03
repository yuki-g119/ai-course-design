# 数据来源与状态

| 数据 | 来源 | 使用说明 |
|---|---|---|
| SST-2 | https://dl.fbaipublicfiles.com/glue/data/SST-2.zip | GLUE版本；测试标签不可假定公开 |
| IMDB | https://ai.stanford.edu/~amaas/data/sentiment/ | 保留官方划分 |
| African Wildlife | https://docs.ultralytics.com/datasets/detect/african-wildlife/ | 公开四类动物版本，是否等同教师版本尚未确认 |
| Stanford Background | https://dags.stanford.edu/projects/scenedataset.html | 图片及像素标签；忽略标签需核对 |
| Omniglot | https://github.com/brendenlake/omniglot | 保留background/evaluation字符划分 |
| MNIST、工件图像 | 上学期本地数据 | 通过本地路径配置引用 |
| 月度序列、用电量与答案 | 教师提供文件 | 原件留本地；答案仅用于最终评价 |

下载工具在本地 数据/download_manifest.json 保存来源、文件大小及SHA-256。
第三方数据与模型遵循各自许可，不随本仓库再分发。
