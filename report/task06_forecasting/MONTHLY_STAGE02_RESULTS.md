# 子任务6.1：固定基线与小预算调参结果

所有选择仅用内部验证。基线18组全部完成后才启动调参；全部超参数和重训权重冻结后，统一评价最终测试。
采用实际NeuralForecast类的forward接口及自定义PyTorch训练器，并非NeuralForecast.fit默认配方。
每数据集开发末12个月为内部验证，300步预算、每25步记录；单验证起点及单种子2026限制了结论稳定性。

| 数据 | 开发/测试 | 内部训练/验证 | 基线回看 | h | 基线训练窗口 | 最大步数 |
|---|---|---|---:|---:|---:|---:|
| air_passengers | 115/29 | 103/12 | 24 | 12 | 68 | 300 |
| industrial_sales | 260/65 | 248/12 | 24 | 12 | 213 | 300 |
| industrial_index | 1000/250 | 988/12 | 24 | 12 | 953 | 300 |

课程到实际类映射：NEATS→NBEATS，NHiTS→NHITS，Dlinear→DLinear，AutoFormer→Autoformer；LSTM、Informer保持原名。

## 滚动起点：h=12，逐月起点，仅完整12步窗口

滚动指标按origin-target配对汇总，重叠时间戳会重复计数；不能与固定起点的逐时间戳指标混排。

### air_passengers

| 类名 | 版本 | MAE | RMSE | sMAPE % | MASE | 起点数 | 配对数 | 推理秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | baseline | 33.4272 | 38.1671 | 7.669 | 1.1363 | 18 | 216 | 0.108 |
| LSTM | tuned | 27.9363 | 31.8121 | 6.419 | 0.9497 | 18 | 216 | 0.026 |
| NBEATS | baseline | 29.8957 | 38.0002 | 7.023 | 1.0163 | 18 | 216 | 0.083 |
| NBEATS | tuned | 23.3613 | 30.4464 | 5.543 | 0.7941 | 18 | 216 | 0.051 |
| NHITS | baseline | 26.1178 | 35.0445 | 6.132 | 0.8878 | 18 | 216 | 0.066 |
| NHITS | tuned | 24.7085 | 31.5537 | 5.894 | 0.8399 | 18 | 216 | 0.056 |
| DLinear | baseline | 33.6952 | 47.0697 | 7.568 | 1.1454 | 18 | 216 | 0.039 |
| DLinear | tuned | 33.6952 | 47.0697 | 7.568 | 1.1454 | 18 | 216 | 0.038 |
| Autoformer | baseline | 27.2006 | 32.9212 | 6.262 | 0.9246 | 18 | 216 | 0.398 |
| Autoformer | tuned | 39.6788 | 51.3403 | 8.863 | 1.3488 | 18 | 216 | 0.232 |
| Informer | baseline | 53.0669 | 66.0575 | 12.177 | 1.8039 | 18 | 216 | 0.195 |
| Informer | tuned | 49.7147 | 61.2085 | 11.401 | 1.6900 | 18 | 216 | 0.121 |
| Naive | statistical | 81.7731 | 102.3289 | 18.639 | 2.7797 | 18 | 216 | 0.007 |
| SeasonalNaive | statistical | 46.7731 | 50.0508 | 11.163 | 1.5900 | 18 | 216 | 0.012 |
### industrial_sales

| 类名 | 版本 | MAE | RMSE | sMAPE % | MASE | 起点数 | 配对数 | 推理秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | baseline | 678.7518 | 836.2930 | 5.680 | 1.7851 | 54 | 648 | 0.095 |
| LSTM | tuned | 632.3761 | 790.7277 | 5.363 | 1.6632 | 54 | 648 | 0.086 |
| NBEATS | baseline | 483.3481 | 625.2647 | 4.168 | 1.2712 | 54 | 648 | 0.153 |
| NBEATS | tuned | 491.7891 | 621.0505 | 4.221 | 1.2934 | 54 | 648 | 0.135 |
| NHITS | baseline | 401.0944 | 516.1986 | 3.412 | 1.0549 | 54 | 648 | 0.133 |
| NHITS | tuned | 419.7343 | 541.1390 | 3.601 | 1.1039 | 54 | 648 | 0.149 |
| DLinear | baseline | 554.0366 | 715.7995 | 4.835 | 1.4571 | 54 | 648 | 0.083 |
| DLinear | tuned | 408.5420 | 519.3705 | 3.530 | 1.0745 | 54 | 648 | 0.089 |
| Autoformer | baseline | 466.9432 | 585.9025 | 4.027 | 1.2281 | 54 | 648 | 0.769 |
| Autoformer | tuned | 593.1318 | 757.3609 | 5.147 | 1.5600 | 54 | 648 | 0.671 |
| Informer | baseline | 1643.1645 | 1948.3446 | 14.304 | 4.3216 | 54 | 648 | 0.379 |
| Informer | tuned | 1171.0071 | 1479.3259 | 9.950 | 3.0798 | 54 | 648 | 0.370 |
| Naive | statistical | 1556.7253 | 1981.3579 | 13.549 | 4.0943 | 54 | 648 | 0.028 |
| SeasonalNaive | statistical | 558.7006 | 694.0557 | 4.760 | 1.4694 | 54 | 648 | 0.017 |
### industrial_index

| 类名 | 版本 | MAE | RMSE | sMAPE % | MASE | 起点数 | 配对数 | 推理秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | baseline | 4.1231 | 4.9125 | 4.276 | 2.2628 | 239 | 2868 | 0.403 |
| LSTM | tuned | 4.2648 | 4.9792 | 4.422 | 2.3405 | 239 | 2868 | 0.390 |
| NBEATS | baseline | 2.1288 | 3.7249 | 2.189 | 1.1683 | 239 | 2868 | 0.695 |
| NBEATS | tuned | 2.7051 | 4.1713 | 2.776 | 1.4845 | 239 | 2868 | 0.594 |
| NHITS | baseline | 2.0310 | 3.5547 | 2.097 | 1.1146 | 239 | 2868 | 0.603 |
| NHITS | tuned | 2.3499 | 3.5479 | 2.445 | 1.2896 | 239 | 2868 | 0.598 |
| DLinear | baseline | 4.1599 | 6.0086 | 4.242 | 2.2830 | 239 | 2868 | 0.374 |
| DLinear | tuned | 4.4381 | 6.1876 | 4.543 | 2.4356 | 239 | 2868 | 0.368 |
| Autoformer | baseline | 3.2190 | 4.9255 | 3.311 | 1.7666 | 239 | 2868 | 2.844 |
| Autoformer | tuned | 3.2153 | 4.9237 | 3.306 | 1.7646 | 239 | 2868 | 3.224 |
| Informer | baseline | 7.1496 | 8.0047 | 7.513 | 3.9237 | 239 | 2868 | 1.618 |
| Informer | tuned | 10.9461 | 11.5458 | 11.786 | 6.0072 | 239 | 2868 | 1.615 |
| Naive | statistical | 2.1011 | 3.3388 | 2.190 | 1.1531 | 239 | 2868 | 0.072 |
| SeasonalNaive | statistical | 3.4470 | 4.6338 | 3.588 | 1.8917 | 239 | 2868 | 0.072 |
## 固定起点：12步分块递推覆盖全部尾段

后续输入只回填预测值，不使用测试期真实值；不是直接29/65/250输出头。

### air_passengers

| 类名 | 版本 | MAE | RMSE | sMAPE % | MASE | 起点数 | 配对数 | 推理秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | baseline | 38.3353 | 51.0783 | 8.649 | 1.3031 | 1 | 29 | 0.004 |
| LSTM | tuned | 34.3065 | 42.8742 | 7.765 | 1.1662 | 1 | 29 | 0.003 |
| NBEATS | baseline | 49.0291 | 60.2215 | 11.266 | 1.6667 | 1 | 29 | 0.008 |
| NBEATS | tuned | 50.2472 | 62.1881 | 11.397 | 1.7081 | 1 | 29 | 0.008 |
| NHITS | baseline | 48.2519 | 60.7296 | 11.266 | 1.6402 | 1 | 29 | 0.008 |
| NHITS | tuned | 49.4629 | 60.9537 | 11.294 | 1.6814 | 1 | 29 | 0.006 |
| DLinear | baseline | 33.4464 | 40.4643 | 7.527 | 1.1370 | 1 | 29 | 0.003 |
| DLinear | tuned | 33.4464 | 40.4643 | 7.527 | 1.1370 | 1 | 29 | 0.007 |
| Autoformer | baseline | 41.6675 | 45.4321 | 9.525 | 1.4164 | 1 | 29 | 0.035 |
| Autoformer | tuned | 63.1747 | 76.6863 | 14.031 | 2.1475 | 1 | 29 | 0.035 |
| Informer | baseline | 55.5245 | 73.6216 | 12.498 | 1.8875 | 1 | 29 | 0.017 |
| Informer | tuned | 52.2172 | 67.4850 | 11.688 | 1.7750 | 1 | 29 | 0.016 |
| Naive | statistical | 81.4483 | 93.1339 | 18.057 | 2.7687 | 1 | 29 | 0.000 |
| SeasonalNaive | statistical | 64.7586 | 75.2339 | 15.430 | 2.2014 | 1 | 29 | 0.000 |
### industrial_sales

| 类名 | 版本 | MAE | RMSE | sMAPE % | MASE | 起点数 | 配对数 | 推理秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | baseline | 1198.2803 | 1544.6337 | 10.059 | 3.1515 | 1 | 65 | 0.011 |
| LSTM | tuned | 1202.8635 | 1569.5793 | 10.383 | 3.1636 | 1 | 65 | 0.007 |
| NBEATS | baseline | 767.6367 | 1009.5093 | 6.421 | 2.0189 | 1 | 65 | 0.014 |
| NBEATS | tuned | 827.8760 | 1014.7769 | 6.933 | 2.1774 | 1 | 65 | 0.012 |
| NHITS | baseline | 608.4084 | 748.0204 | 5.078 | 1.6001 | 1 | 65 | 0.016 |
| NHITS | tuned | 867.0218 | 1156.1145 | 7.327 | 2.2803 | 1 | 65 | 0.018 |
| DLinear | baseline | 807.8855 | 1004.0359 | 6.798 | 2.1248 | 1 | 65 | 0.010 |
| DLinear | tuned | 636.8246 | 791.6246 | 5.408 | 1.6749 | 1 | 65 | 0.007 |
| Autoformer | baseline | 713.2725 | 961.3100 | 6.076 | 1.8759 | 1 | 65 | 0.073 |
| Autoformer | tuned | 1118.2005 | 1456.3008 | 9.397 | 2.9409 | 1 | 65 | 0.070 |
| Informer | baseline | 2411.8242 | 2854.2632 | 21.675 | 6.3432 | 1 | 65 | 0.036 |
| Informer | tuned | 2074.8698 | 2520.3003 | 18.369 | 5.4570 | 1 | 65 | 0.039 |
| Naive | statistical | 1330.3385 | 1677.9312 | 11.315 | 3.4988 | 1 | 65 | 0.000 |
| SeasonalNaive | statistical | 1385.0462 | 1701.1871 | 11.947 | 3.6427 | 1 | 65 | 0.001 |
### industrial_index

| 类名 | 版本 | MAE | RMSE | sMAPE % | MASE | 起点数 | 配对数 | 推理秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | baseline | 5.0167 | 5.8234 | 5.207 | 2.7532 | 1 | 250 | 0.030 |
| LSTM | tuned | 5.3621 | 6.1788 | 5.572 | 2.9427 | 1 | 250 | 0.046 |
| NBEATS | baseline | 23.7658 | 29.9077 | 20.364 | 13.0426 | 1 | 250 | 0.052 |
| NBEATS | tuned | 41.4624 | 53.3912 | 31.625 | 22.7545 | 1 | 250 | 0.048 |
| NHITS | baseline | 16.2841 | 20.1583 | 14.756 | 8.9367 | 1 | 250 | 0.052 |
| NHITS | tuned | 6.8036 | 7.6292 | 7.136 | 3.7338 | 1 | 250 | 0.047 |
| DLinear | baseline | 17.4730 | 21.3355 | 15.782 | 9.5892 | 1 | 250 | 0.033 |
| DLinear | tuned | 12.9200 | 15.8718 | 12.077 | 7.0905 | 1 | 250 | 0.030 |
| Autoformer | baseline | 8.0086 | 10.4318 | 7.721 | 4.3951 | 1 | 250 | 0.256 |
| Autoformer | tuned | 8.9746 | 10.8690 | 8.643 | 4.9252 | 1 | 250 | 0.261 |
| Informer | baseline | 7.9984 | 8.9466 | 8.443 | 4.3895 | 1 | 250 | 0.143 |
| Informer | tuned | 34.8654 | 37.3403 | 44.307 | 19.1341 | 1 | 250 | 0.134 |
| Naive | statistical | 8.2785 | 9.2277 | 8.752 | 4.5432 | 1 | 250 | 0.001 |
| SeasonalNaive | statistical | 8.8840 | 9.8491 | 9.431 | 4.8755 | 1 | 250 | 0.001 |

## 搜索预算与状态

每study最多5个trial，trial 0显式复用已有基线，不重复声称新训练。其余最多4次新训练；学习率对数范围[1e-4,3e-3]、窗口12/24、非DLinear隐藏维32/64。study上限180秒、trial上限60秒，每25步检查，可能存在至下一个检查点的短暂超限。
剪枝使用MedianPruner（前2个trial不剪，100步warmup）。超时映射为PRUNED，并另记wallclock_timeout；不虚构Optuna原生TIMEOUT状态。

trial 0纳入了已测基线，因此最佳验证分数不劣于基线部分来自候选集合设计，不能当作泛化提升的证据。最终测试上的调优收益可以为负；不因测试变差重新选择参数。每study最多5点不足以稳定估计参数重要性。

| 数据 | 实际类 | 基线验证MAE | 最佳验证MAE | 最佳trial | trial状态 |
|---|---|---:|---:|---:|---|
| air_passengers | LSTM | 15.6465 | 15.0137 | 1 | 0:COMPLETE, 1:COMPLETE, 2:PRUNED, 3:PRUNED, 4:PRUNED |
| air_passengers | NBEATS | 21.4318 | 13.3074 | 2 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:PRUNED, 4:PRUNED |
| air_passengers | NHITS | 14.7724 | 12.9276 | 2 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:PRUNED, 4:PRUNED |
| air_passengers | DLinear | 16.8021 | 16.8021 | 0 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:PRUNED, 4:PRUNED |
| air_passengers | Autoformer | 30.5571 | 13.7422 | 1 | 0:COMPLETE, 1:COMPLETE, 2:PRUNED, 3:PRUNED, 4:PRUNED |
| air_passengers | Informer | 28.6200 | 18.3497 | 2 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:PRUNED, 4:PRUNED |
| industrial_sales | LSTM | 616.2299 | 438.7340 | 2 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:PRUNED, 4:PRUNED |
| industrial_sales | NBEATS | 324.6670 | 218.9830 | 1 | 0:COMPLETE, 1:COMPLETE, 2:PRUNED, 3:PRUNED, 4:PRUNED |
| industrial_sales | NHITS | 327.7414 | 295.9238 | 1 | 0:COMPLETE, 1:COMPLETE, 2:PRUNED, 3:PRUNED, 4:PRUNED |
| industrial_sales | DLinear | 380.4819 | 352.1790 | 1 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:PRUNED, 4:PRUNED |
| industrial_sales | Autoformer | 392.0172 | 388.9908 | 1 | 0:COMPLETE, 1:COMPLETE, 2:PRUNED, 3:PRUNED, 4:PRUNED |
| industrial_sales | Informer | 965.9377 | 747.7679 | 2 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:PRUNED, 4:PRUNED |
| industrial_index | LSTM | 2.9659 | 1.1516 | 1 | 0:COMPLETE, 1:COMPLETE, 2:PRUNED, 3:PRUNED, 4:PRUNED |
| industrial_index | NBEATS | 3.8222 | 3.5310 | 4 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:PRUNED, 4:COMPLETE |
| industrial_index | NHITS | 3.6356 | 2.6388 | 4 | 0:COMPLETE, 1:COMPLETE, 2:PRUNED, 3:COMPLETE, 4:COMPLETE |
| industrial_index | DLinear | 5.6170 | 4.6978 | 3 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:COMPLETE, 4:PRUNED |
| industrial_index | Autoformer | 3.2426 | 3.2426 | 0 | 0:COMPLETE, 1:COMPLETE, 2:PRUNED, 3:PRUNED, 4:PRUNED |
| industrial_index | Informer | 2.1265 | 1.5039 | 1 | 0:COMPLETE, 1:COMPLETE, 2:COMPLETE, 3:PRUNED, 4:PRUNED |

### 冻结的最佳超参数

| 数据 | 实际类 | 回看 | 学习率 | 隐藏维 | 选定步数 |
|---|---|---:|---:|---:|---:|
| air_passengers | LSTM | 24 | 0.00277082 | 64 | 300 |
| air_passengers | NBEATS | 12 | 0.00222185 | 64 | 125 |
| air_passengers | NHITS | 12 | 0.00222185 | 64 | 125 |
| air_passengers | DLinear | 24 | 0.00100000 | 不适用 | 150 |
| air_passengers | Autoformer | 24 | 0.00277082 | 64 | 50 |
| air_passengers | Informer | 12 | 0.00222185 | 64 | 250 |
| industrial_sales | LSTM | 12 | 0.00222185 | 64 | 150 |
| industrial_sales | NBEATS | 24 | 0.00277082 | 64 | 225 |
| industrial_sales | NHITS | 24 | 0.00277082 | 64 | 150 |
| industrial_sales | DLinear | 24 | 0.00277082 | 不适用 | 225 |
| industrial_sales | Autoformer | 24 | 0.00277082 | 64 | 150 |
| industrial_sales | Informer | 12 | 0.00222185 | 64 | 275 |
| industrial_index | LSTM | 24 | 0.00277082 | 64 | 50 |
| industrial_index | NBEATS | 24 | 0.00034455 | 64 | 50 |
| industrial_index | NHITS | 24 | 0.00034455 | 64 | 25 |
| industrial_index | DLinear | 24 | 0.00066773 | 不适用 | 100 |
| industrial_index | Autoformer | 24 | 0.00100000 | 64 | 250 |
| industrial_index | Informer | 24 | 0.00277082 | 64 | 300 |

## 计时与复现边界

选择训练、全部开发数据重训、最终推理分别记录。训练分钟不可直接当成纯模型算力排名；训练器保存恢复状态的I/O包含在记录耗时内。
MASE分母为相应完整开发前缀的12月季节性绝对差均值，两种协议使用相同分母。所有指标反归一化后计算，sMAPE分母下限1e-8。
所有失败、剪枝与中断记录保留。未运行多种子或更大搜索；300步内最优不等于充分收敛。最终测试结果不用于重选参数或检查点。

## 实测训练资源（分阶段计时）

以下为基线选择训练及冻结后全开发集重训；单位分别为秒、MiB。allocated/reserved 是各次运行记录的峰值，不代表设备总显存。重训步数按内部验证最佳轮次冻结。

| 数据 | 类名 | 版本 | 选择最佳步 | 选择训练秒 | 选择 allocated/reserved MiB | 重训步数 | 重训秒 | 重训 allocated/reserved MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| air_passengers | LSTM | baseline | 300 | 1.404 | 35.70/58.00 | 300 | 1.709 | 35.70/58.00 |
| air_passengers | LSTM | tuned | 300 | 2.396 | 35.70/58.00 | 300 | 0.782 | 35.70/58.00 |
| air_passengers | NBEATS | baseline | 175 | 2.034 | 17.10/40.00 | 175 | 1.534 | 17.10/40.00 |
| air_passengers | NBEATS | tuned | 125 | 4.914 | 17.05/40.00 | 125 | 0.897 | 17.05/40.00 |
| air_passengers | NHITS | baseline | 250 | 1.975 | 17.10/40.00 | 250 | 2.067 | 17.10/40.00 |
| air_passengers | NHITS | tuned | 125 | 2.604 | 17.03/40.00 | 125 | 1.138 | 17.04/40.00 |
| air_passengers | DLinear | baseline | 150 | 0.625 | 16.31/40.00 | 150 | 0.407 | 16.63/40.00 |
| air_passengers | DLinear | tuned | 150 | 0.625 | 16.31/40.00 | 150 | 0.572 | 16.31/40.00 |
| air_passengers | Autoformer | baseline | 300 | 11.124 | 55.48/80.00 | 300 | 16.535 | 55.48/80.00 |
| air_passengers | Autoformer | tuned | 50 | 10.046 | 55.48/80.00 | 50 | 2.284 | 55.48/80.00 |
| air_passengers | Informer | baseline | 250 | 6.400 | 36.69/56.00 | 250 | 8.449 | 36.69/56.00 |
| air_passengers | Informer | tuned | 250 | 6.048 | 29.62/50.00 | 250 | 11.690 | 29.62/50.00 |
| industrial_sales | LSTM | baseline | 275 | 1.138 | 35.72/58.00 | 275 | 1.720 | 35.72/64.00 |
| industrial_sales | LSTM | tuned | 150 | 1.299 | 30.21/54.00 | 150 | 0.512 | 30.21/54.00 |
| industrial_sales | NBEATS | baseline | 100 | 2.588 | 17.12/40.00 | 100 | 1.351 | 17.12/40.00 |
| industrial_sales | NBEATS | tuned | 225 | 2.754 | 17.12/40.00 | 225 | 3.242 | 17.12/40.00 |
| industrial_sales | NHITS | baseline | 275 | 2.690 | 17.12/40.00 | 275 | 4.039 | 17.12/40.00 |
| industrial_sales | NHITS | tuned | 150 | 2.519 | 17.12/40.00 | 150 | 1.900 | 17.12/40.00 |
| industrial_sales | DLinear | baseline | 300 | 0.956 | 16.33/40.00 | 300 | 1.360 | 16.68/40.00 |
| industrial_sales | DLinear | tuned | 225 | 0.919 | 16.33/40.00 | 225 | 0.776 | 16.33/40.00 |
| industrial_sales | Autoformer | baseline | 175 | 10.746 | 55.50/80.00 | 175 | 12.216 | 55.50/80.00 |
| industrial_sales | Autoformer | tuned | 150 | 12.961 | 55.50/80.00 | 150 | 9.207 | 55.50/80.00 |
| industrial_sales | Informer | baseline | 225 | 5.986 | 36.71/56.00 | 225 | 5.320 | 36.71/56.00 |
| industrial_sales | Informer | tuned | 275 | 6.632 | 29.63/50.00 | 275 | 9.612 | 29.63/50.00 |
| industrial_index | LSTM | baseline | 100 | 0.948 | 35.82/58.00 | 100 | 0.505 | 35.82/64.00 |
| industrial_index | LSTM | tuned | 50 | 1.296 | 35.82/58.00 | 50 | 0.283 | 35.82/60.00 |
| industrial_index | NBEATS | baseline | 100 | 2.327 | 17.22/40.00 | 100 | 1.644 | 17.22/42.00 |
| industrial_index | NBEATS | tuned | 50 | 4.349 | 17.22/40.00 | 50 | 0.404 | 17.22/42.00 |
| industrial_index | NHITS | baseline | 25 | 2.167 | 17.23/40.00 | 25 | 0.194 | 17.23/42.00 |
| industrial_index | NHITS | tuned | 25 | 5.706 | 17.23/40.00 | 25 | 0.186 | 17.23/40.00 |
| industrial_index | DLinear | baseline | 75 | 0.688 | 16.43/40.00 | 75 | 0.187 | 16.79/40.00 |
| industrial_index | DLinear | tuned | 100 | 1.356 | 16.43/40.00 | 100 | 0.244 | 16.43/40.00 |
| industrial_index | Autoformer | baseline | 250 | 9.719 | 55.60/80.00 | 250 | 8.051 | 55.60/80.00 |
| industrial_index | Autoformer | tuned | 250 | 9.719 | 55.60/80.00 | 250 | 9.962 | 55.60/80.00 |
| industrial_index | Informer | baseline | 300 | 5.489 | 36.81/56.00 | 300 | 5.235 | 36.82/56.00 |
| industrial_index | Informer | tuned | 300 | 6.850 | 36.81/56.00 | 300 | 4.833 | 36.82/56.00 |

## 结果分析与解释边界

以下最小值仅用于描述完整冻结矩阵的测试结果，不据此重新选模、改参数或重新训练。

- rolling / air_passengers：矩阵最低 MAE 为 NBEATS (tuned)，23.3613。
- rolling / industrial_sales：矩阵最低 MAE 为 NHITS (baseline)，401.0944。
- rolling / industrial_index：矩阵最低 MAE 为 NHITS (baseline)，2.0310。

rolling 协议下，调参后测试 MAE 改善 8/18、相同 1/18、变差 9/18。

- fixed / air_passengers：矩阵最低 MAE 为 DLinear (baseline)，33.4464。
- fixed / industrial_sales：矩阵最低 MAE 为 NHITS (baseline)，608.4084。
- fixed / industrial_index：矩阵最低 MAE 为 LSTM (baseline)，5.0167。

fixed 协议下，调参后测试 MAE 改善 6/18、相同 1/18、变差 11/18。

内部验证改进不保证测试改进。例如 AirPassengers 的 Autoformer 滚动 MAE 由 27.2006 变为 39.6788；保留该负结果，不能根据测试分数回退或重调。单一末年验证窗口及小预算搜索可能对特定时期适配过度。

工业指数的 Naive 滚动 RMSE 为 3.3388，优于基线 NHITS 的 3.5547；较低 MAE 并不等于所有指标占优，朴素基线具有实际比较价值。

工业指数基线 NBEATS 的滚动 MAE 为 2.1288，固定起点 MAE 为 23.7658，固定起点图显示长期趋势漂移。该现象与无真实值反馈的递推风险一致，但两种协议的预测跨度与配对权重不同，不能把全部差值都归因为误差累积。

4/18 个固定基线的最佳检查点位于 300 步预算末端；当前结果是固定预算基准，不能声称所有模型已充分收敛。未做多随机种子显著性检验。
