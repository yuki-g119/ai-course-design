# 任务四阶段一：由用户运行并确认

本轮交付可执行代码；真实715张图的完整审计、叠图和固定划分尚未运行。
测试只使用临时合成数据，不代表真实数据已经通过检查。

## 文件职责

- `src/task04_segmentation/common.py`：路径、SHA-256、严格标签读取、-1→255映射、缩放/padding参考实现。
- `audit.py`：图像完整解码、主干配对、标签尺寸和整数值、逐类像素/图像/4连通区域统计、重复候选、原图/标签/叠加图。
- `splits.py`：精确重复和近重复候选的并查集分组、多标签贪心分层、整图划分和交叉检查。
- `configs/task04_segmentation/audit.yaml`：种子2026、目标500/72/143、候选类别及颜色、近重复阈值、小区域阈值。
- `tests/test_task04.py`：临时合成数据的单元测试与端到端审计/划分/显式冻结测试。

`configs/paths.local.yaml` 已增加 `task04` 项，保留其他任务原有配置。数据、加工输出、SAM权重均继续位于被Git忽略的本地目录。

## 运行命令

在仓库根目录，先运行真实审计，再生成固定划分：

```powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m unittest tests.test_task04 -v
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -u -m src.task04_segmentation.audit
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task04_segmentation.splits
```

原始文件只读；不会安装分割依赖、下载SAM或开始训练。审计若发现非法值、全忽略、配对/解码/尺寸异常，会保存错误并退出；划分拒绝有错误的审计。

## 预期产物（数量以实际运行结果为准）

```text
results/task04_segmentation/
├─ audit/
│  ├─ audit.json                  # 总统计、逐文件记录、错误、重复/近重复候选
│  ├─ classes_candidate.json      # 候选语义名/颜色，待人工核对
│  └─ overlays/                   # 每类最多2例，共最多16张三联图
└─ splits/
   ├─ split.json                  # ID、组、集合、方法、审计哈希
   ├─ split.csv                   # 可读整图划分清单
   └─ boundary_checks.json        # 组、字节哈希、解码像素哈希交叉检查
```

叠图选择每类面积最大的前两张，保证候选类别可见。原图/候选标签图/透明叠加使用同一颜色表，忽略像素在标签图中为白色；叠加图忽略处保留原图。

## 人工核对后再冻结

候选数值类别按本地README列举顺序配置：0 sky、1 tree、2 road、3 grass、4 water、5 building、6 mountain、7 foreground object。
这些名称必须先通过叠图核对，不能把“文件只出现0—7”当作语义对应关系已证实。
若名称或颜色需改，修改配置并重跑审计，再核对。确认后才运行：

```powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' -m src.task04_segmentation.audit --confirm-mapping
```

将新增 `audit/classes_frozen.json`，记录显式确认、审计哈希和映射。该命令会复核原始文件哈希及审计配置，拒绝覆盖不同的冻结映射。训练阶段必须另行检查冻结文件与审计一致。

## 指标与分组边界

原始0是有效语义类别，不是未标注背景；只接受 `.regions.txt`。原始-1映射255，未来损失与指标排除255。
图像双线性缩放、标签最近邻，padding标签填255。不存在独立“电线杆”类别。

连通区域按4连通统计；小区域分别统计面积≤16/64/256像素的区域数。像素比例分母是8类有效像素总数，未知像素单独报告。
近重复对全图两两比较：64位dHash汉明距离≤4，并且32×32 RGB缩略图归一化RMSE≤0.035。它是启发式线索，不证明语义重复，可能漏检或误报。
精确字节重复、相同解码RGB和近重复候选都保守地分到同一组，不静默删除图片；不同标签版本会标记。

划分采用“稀有类别优先＋多标签图像出现数目标”的固定种子贪心方法，不保证全局最优。优先满足500/72/143容量，组无法容纳时允许偏离并报告实际数量。每集合的类别出现数、像素数和缺失类别警告均公开，不能据此宣称严格等分布。
全图在切patch前划分；测试集后续不参与训练、选模和调参。本阶段只为数据隔离检查读取全部标签的存在性与统计。
目前没有经核实的官方划分协议；审计只列出可能的划分文件，不根据文件名将其认定为官方清单。

完成后请核对 `audit.json` 的errors、类别出现与小区域统计、叠图、`boundary_checks.json` 及实际划分数量，再确认进入阶段二。
