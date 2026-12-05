# 任务六第一阶段实测结果

**仅为工程Smoke Test，不是正式训练结果，也不构成模型排名。未执行Optuna搜索或最终测试集评价。**

## 环境

独立环境：`F:\学习\大三\人工智能\runs\task06_env\Scripts\python.exe`。新增依赖只安装在本地时序环境，复用原GPU运行库。

| 包 | 实际版本 |
|---|---|
| torch | 2.12.0+cu126 |
| numpy | 2.2.6 |
| pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| optuna | 5.1.0 |
| neuralforecast | 3.3.0 |
| pytorch-lightning | 2.6.6 |
| statsmodels | 0.15.0 |
| u8darts | 未安装 |

## 数据与划分

| 数据集 | 原始行数 | 时间缺口 | 开发/测试（原始行） | 内部训练/验证（加工网格） |
|---|---:|---:|---|---|
| air_passengers | 144 | 0 | 115 / 29 | 103 / 12 |
| industrial_sales | 325 | 0 | 260 / 65 | 248 / 12 |
| industrial_index | 1250 | 0 | 1000 / 250 | 988 / 12 |
| electricity | 52571 | 13 | 42056 / 10515 | 41897 / 168 |

月度开发/测试严格为115/29、260/65、1000/250。各开发部分末12个月作内部验证。小时数据先按原始行80%边界确定时间，再前向补齐内部缺口；不按加工网格重选原始边界。
小时起始缺口不回填：从已有2004-05-01 01:00开始，内部12个缺口仅前向填充，`observed`标记保留。加工网格共52583行。没有赋时区，也未将春秋缺口武断归因为夏令时。

销售文件名保留课程命名，但S4248SM144NCEN实际为啤酒、葡萄酒和蒸馏酒非耐用品批发销售序列，不是全美国工业销售总量。

## 独立答案文件审计

`数据/决赛答案.xlsx` / `Sheet1`：工作表物理行数含表头5880，有效时间戳4416，空时间戳行1463。目标区间唯一时间戳4416，缺口0，目标值缺失/非有限单元格0。

答案数值未用于训练、调参或本阶段误差计算。它将作为后续冻结方案后的独立最终评价真值，不能提前调参。

## 自定义最小闭环

自定义`DLinearSmoke`为单变量移动平均分解＋两个线性预测头，明确区别于第三方DLinear实现。每数据集仅5次优化器更新；小时训练窗口限于训练前缀末1440个标签位置，回看168小时、预测24小时。月度回看24、预测12。
日历特征生成6列并核验，但自定义单变量模型未使用它们；小时Informer/TimesNet接口已验证已知未来日历特征的传递。

| 数据 | Naive RMSE | DLinearSmoke RMSE | 5步训练秒数 | 峰值allocated MiB | 峰值reserved MiB |
|---|---:|---:|---:|---:|---:|
| air_passengers | 105.4364 | 129.7340 | 0.2790 | 16.27 | 22.00 |
| industrial_sales | 1261.4482 | 4118.5377 | 0.0189 | 16.27 | 22.00 |
| industrial_index | 1.9661 | 58.4183 | 0.0205 | 16.27 | 22.00 |
| electricity | 1524.0400 | 1653.5469 | 0.0184 | 16.42 | 22.00 |

此处指标只评价单个内部验证起点，不覆盖最终测试段。五步学习不足以比较模型优劣；冷启动、极小网络和未充分预热使这些耗时不能直接外推完整训练。

## 第三方接口实测

| 数据/实际模型类 | 优化步数 | fit秒 | predict秒 | allocated MiB | reserved MiB | 重载 |
|---|---:|---:|---:|---:|---:|---|
| air_passengers_LSTM | 2 | 0.318 | 0.017 | 24.63 | 42.00 | passed |
| air_passengers_NBEATS | 2 | 0.071 | 0.017 | 16.32 | 22.00 | passed |
| air_passengers_NHITS | 2 | 0.053 | 0.019 | 16.31 | 22.00 | passed |
| air_passengers_DLinear | 2 | 0.067 | 0.026 | 16.28 | 22.00 | passed |
| air_passengers_Autoformer | 2 | 0.302 | 0.053 | 17.18 | 22.00 | passed |
| air_passengers_Informer | 2 | 0.189 | 0.024 | 17.48 | 22.00 | passed |
| air_passengers_TimesNet | 2 | 0.375 | 0.025 | 16.93 | 22.00 | passed |
| electricity_Informer | 2 | 0.107 | 0.040 | 19.99 | 24.00 | passed |
| electricity_TimesNet | 2 | 0.121 | 0.029 | 18.71 | 24.00 | passed |

实际名称为LSTM、NBEATS、NHITS、DLinear、Autoformer、Informer、TimesNet。NEATS暂按NBEATS候选映射；TimeNet暂按TimesNet候选映射，不宣称是同一独立算法。准确签名和源文件位置见environment.json，全部调用参数见interface_smoke.json。

## 下一阶段所需证据

继续前先审阅本文件、data_audit.json、time_gaps.json、environment.json、smoke_verification.json及9组接口记录。正式训练步数、搜索空间和预算尚未锁定；建议先做一个模型的有限步数预算试跑，再决定完整18组月度矩阵与小预算Optuna。

MAE/RMSE/MAPE/sMAPE均在原尺度计算，MAPE/sMAPE分母下限1e-8。插补真值点不计分。预测CSV独立读回复算，时间戳与真值对齐；原始CSV哈希均未改变。
