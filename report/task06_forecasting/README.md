# 任务六：第一阶段工程核验

已完成环境隔离、四份CSV审计、时间边界、4个Naive＋自定义DLinearSmoke闭环和9个第三方接口探测。
**均为极少步数工程检查，不是正式实验结论；未运行Optuna搜索或最终测试评价，未使用答案数值训练或计分。**

## 环境

原GPU环境保持不变。`runs/task06_env/` 通过只读路径引用复用原GPU运行库，新增依赖安装在独立环境本地。
这是一套本机叠加环境，依赖 `F:/pytorch_gpu/venv/Lib/site-packages`，并非复制目录到其他电脑即可运行。
本机安装与检查已由agent完成，无需用户手动安装或回传已有日志。需要重建时：

```powershell
& 'F:\pytorch_gpu\venv\Scripts\python.exe' scripts/setup_task06_env.py --install
```

固定依赖见 `requirements/task06.txt`，GPU与数值库约束见 `requirements/task06_constraints.txt`。
安装解析、安装清单、模型签名和实际包路径均保存在 `results/task06_forecasting/audit/`。
未安装Darts，因为已验证的NeuralForecast覆盖本阶段所需模型。

## 复跑命令

在仓库根目录运行：

```powershell
& '.\runs\task06_env\Scripts\python.exe' -m src.task06_forecasting.environment
& '.\runs\task06_env\Scripts\python.exe' -m src.task06_forecasting.audit
& '.\runs\task06_env\Scripts\python.exe' -m src.task06_forecasting.splits
& '.\runs\task06_env\Scripts\python.exe' -m unittest tests.test_task06 -v
& '.\runs\task06_env\Scripts\python.exe' -m src.task06_forecasting.smoke
& '.\runs\task06_env\Scripts\python.exe' -m src.task06_forecasting.interface_smoke
& '.\runs\task06_env\Scripts\python.exe' -m src.task06_forecasting.verify
& '.\runs\task06_env\Scripts\python.exe' -m src.task06_forecasting.summary
```

## 输出导航

- `STAGE01_RESULTS.md`：实测摘要。
- `results/task06_forecasting/audit/environment.json`：实际版本、类/签名与来源路径。
- `audit/data_audit.json`、`audit/time_gaps.json`：四份数据及13个缺口、相邻CSV行号。
- `audit/answer_metadata.json`：独立答案时间覆盖与数值存在性，不导出答案值。
- `audit/smoke_verification.json`：预测复算、边界与原文件哈希校验。
- `splits/`：月度115/29、260/65、1000/250边界及小时回测/未来4416小时边界。
- `metrics/smoke.json`：4个五步闭环的指标、耗时、显存及重载结果。
- `metrics/interface_smoke.json`：9个两步接口探测的参数、耗时、显存和状态。
- `predictions/`：落盘预测，指标在原尺度计算。

后续简写路径均相对 `results/task06_forecasting/`。

## 保留的实验边界

原CSV只读；加工写入 `数据/processed/task06_forecasting/`。
小时起始00:00缺口不回填，内部缺口仅前向填充并保留 `observed`。
不赋时区，不断言春秋缺口必由夏令时造成；先按原始行80%固定时间边界，再补齐。
月度开发部分末12个月为内部验证。独立答案完整，但留待冻结方案后最终评价。
自定义DLinearSmoke与NeuralForecast.DLinear分别记名，不冒充同一实现或论文复现。
TimeNet/NEATS暂按TimesNet/NBEATS候选映射，不宣称名称对应同一个独立算法。

下一阶段先审阅本阶段结果，再验证单模型有限预算训练，之后扩展完整矩阵与Optuna。
