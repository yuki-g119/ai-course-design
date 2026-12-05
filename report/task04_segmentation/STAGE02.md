# 任务四：类别冻结与阶段二工程探测

本阶段只使用训练子样本和合成边界测试。前反向更新仅用于工程验证，探测权重不得用于正式训练；没有正式mIoU/Dice结果，没有使用测试集选模。

## 阶段一自主视觉复核

按用户授权，Agent直接查看指定六张叠图，并补看草地、建筑样例。未见类别编号互换或整图错位，已执行 `audit --confirm-mapping`，生成 `classes_frozen.json`，并重新验证固定划分。详细逐图观察见 `results/task04_segmentation/audit/visual_review.json`。

| 叠图 | 视觉观察与局限 |
|---|---|
| class0_0_3000676 | 天空蓝、草地浅绿、牛只橙，对应0/3/7。未知0，小区域≤64为0。 |
| class1_1_5000130 | 树冠深绿、道路灰、草地浅绿、天空蓝；枝叶边缘较粗，没有系统性错位。27未知像素，35个≤64区域来自矩阵统计，缩略图不能逐一可靠定位。 |
| class2_1_6000045 | 街道路面灰、建筑棕、树绿、天空蓝、车辆/杆件橙；部分行人、自行车和远处小目标未单独标注，是粗标/遗漏风险，不是映射互换。未知0，≤64区域42。 |
| class4_0_0102403 | 水面蓝、船/鸟/栈桥橙、建筑棕，位置一致，帆及细杆边界粗。3个未知像素不能仅凭缩略图精确定位。 |
| class6_0_6000034 | 山岩紫、前景橙、行走平台灰、植被绿；岩石与平台分界有主观性，未见全局错位。未知7，≤64区域3。 |
| class7_0_3001061 | 羊群、人物及部分前景橙，建筑棕、草地浅绿、树深绿；右上背景有白色未知区。未知1324，≤64区域1。 |

额外查看 `class3_0_3000299`（草地/羊）和 `class5_0_6000031`（建筑/铺装地面），支持3/5类别名。road在本数据中也覆盖部分铺装地面，不能按仅车行道理解。所有叠图核查不等于逐像素标注质量认证。

## 重复组协议不变

保留全部715图；train/validation/test=500/72/143，独立组=495/72/142。
`6000068/6000318`、`6000257/6000348`在train；`6000117/6000324`在test，后者标签有6982个不同像素。
三对额外近重复 `1000288/9000288`、`1000875/9000875`、`1001184/9001184`全部在train。
不删样本、不调整测试集；测试集内部标注版本不一致应在最终报告公开，不等同于跨集合泄漏。

## 环境与权重

安装并实际导入：segmentation-models-pytorch 0.6.0、segment-anything 1.0。
torch 2.12.0+cu126、torchvision 0.27.0+cu126、timm 1.0.31保持不变，pip check通过。
ResNet-34来自Torchvision官方URL，核验文件名SHA-256前缀；SAM ViT-B来自Meta官方仓库链接，记录字节数及本地完整SHA-256。SAM未获得官方完整哈希，因此不将本地哈希称为官方校验值。
具体来源、缓存路径、大小及哈希见 `stage02/weights.json`。

## 实现与检查

- `dataset.py`：强制冻结协议一致性，默认拒绝test；支持stretch/letterbox、RGB双线性、标签最近邻、255填充；先去padding再恢复logits，最后argmax。
- `models.py`：Unet/DeepLabV3Plus，ResNet-34 ImageNet编码器严格加载、新解码器；另预留Torchvision完整分割预训练参考接口，未下载该参考权重或训练它。
- `losses.py`：有效像素CE与CE+Dice，忽略255；Dice只平均本批GT出现类别，CE仍约束全部类别；全忽略返回可反传零。
- `metrics.py`：累计混淆矩阵，忽略255；IoU/Dice只忽略零分母类别，Mean Pixel Accuracy忽略GT缺失类。
- `sam_infer.py`：ViT-B、GT框/内部点、按SAM自身质量选掩码、自动无语义模式；BF16-safe NumPy适配不修改第三方包。

两架构在320×256及512×384（宽×高）、微批2/4/8、BF16下各执行两步CE+Dice前反向与AdamW更新。12组全部通过，原图logits尺寸恢复检查通过。表格与计时原数值见 `stage02/probe_results.json`。
这不是长程稳定性或最大批量搜索。可先以512×384、微批8作为阶段三候选，是否提高批量需另测，不为追求利用率数字改变有效batch。

SAM在训练样本0000047（240×320）上测试，编码器实际使用SAM默认最长边1024变换。
框/点来自GT连通区域，属于标注先验，不冒充全自动语义分割。
set_image和predict耗时是单次同步墙钟，包含各自CPU变换、传输/后处理，不是纯GPU基准；框/点decode依赖已缓存图像特征，不能单独与完整监督推理比较。
自动模式points_per_side=8、points_per_batch=8、crop_n_layers=0，FP32生成9个无语义掩码。

初次官方predict()的BF16输出在转NumPy时失败，原始结果及traceback保留为 `probe_results_initial_bf16_numpy_failure.json`。改用predict_torch并对分数/低分辨率logits显式float转换后重测成功；另实测FP32适配输出与官方API的掩码完全一致。
BF16与FP32所选框掩码一致性IoU约0.9385，仅说明精度设置影响，不是GT质量指标；SAM参考设置建议FP32。

## 命令与原始产物

```powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m unittest tests.test_task04 -v
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -u -m src.task04_segmentation.prepare_weights
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -u -m src.task04_segmentation.probe
```

原始记录：`results/task04_segmentation/stage02/`；日志：`runs/task04_stage02_*.log`。
阶段三准备：数据映射与划分冻结、两架构前反向/忽略像素/恢复测试通过、SAM两种接口可运行。尚未进入正式训练。
