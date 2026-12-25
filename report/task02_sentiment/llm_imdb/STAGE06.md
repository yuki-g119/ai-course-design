# 任务二扩展 · 本地推理 API

使用已冻结的 IMDB BERT 与 GPT-2 检查点。启动和验证完成时核对两组权重及分词器文件的 SHA-256。两个模型同时驻留 RTX 4060 Laptop GPU，使用 FP32、SDPA、右侧动态填充与 512 Token 开头截断。GPT-2 通过注意力掩码取最后有效位置。服务只接收评论文本，传入与实验一致的清洗后英文影评可直接比较。

## 本机演示

在仓库根目录的 PowerShell 运行。依赖已安装在项目的 runs 目录。如需恢复依赖，在原有任务二 GPU 环境中运行下方注释行。

```powershell
$py = 'F:\pytorch_gpu\venv\Scripts\python.exe'
# & $py -m pip install --no-deps --target runs/task02_sentiment/llm_imdb/api_deps -r requirements/task02_local_api.txt
& $py -m src.task02_sentiment.llm_imdb.local_api
```

在第二个终端执行。结束时在服务终端按 Ctrl+C。

```powershell
$root = 'http://127.0.0.1:8765'
Invoke-RestMethod "$root/health"
Invoke-RestMethod "$root/models"
Invoke-RestMethod "$root/predict/bert" -Method Post -ContentType 'application/json' -Body '{"text":"The movie was wonderful."}'
Invoke-RestMethod "$root/batch/gpt2" -Method Post -ContentType 'application/json' -Body '{"texts":["The movie was wonderful.","The plot never made sense."]}'
```

两个模型均支持 /predict 和 /batch。单条上限 50,000 字符，每批 1～16 条。返回模型名称、二分类标签和正面概率。接口拒绝额外字段、空白文本、类型错误和非法 JSON。仅监听本机回环地址，不开启访问日志，不需要云端密钥。服务以互斥锁串行访问 GPU。

## 验证与计时

先停止演示服务，再运行以下命令。验证模式自动启动并关闭本地服务。

```powershell
& $py -m src.task02_sentiment.llm_imdb.local_api --verify
& $py -m src.task02_sentiment.llm_imdb.local_api.figures
```

从内部验证集按种子 2026 和用途 local-api-check 做稳定哈希抽样，正负各 32 条。参考路径复用原分词器、encode、PadBatch 和冻结网络，批量为 4。HTTP 路径从检查点目录加载分词器，客户端通过真实 TCP 连接请求同一进程内的 Uvicorn。检查所有标签及正类概率绝对误差（阈值 0.0001）。同一个模型的三个批量复用同一批验证影评，不能视为独立样本。

两条计时路径均从内存文本开始，含分词、填充、数据传输、GPU 推理、概率回读及结果构造。HTTP 另含本机往返、请求校验、排队及序列化。复用连接，单客户端串行调用，不含模型启动。每组预热 5 次，批量 1、4、16 分别计时 64、32、32 个请求，即按相同顺序完整遍历影评 1、2、8 遍。吞吐量以总影评数除以总耗时计算。两条路径分别测量，差值受系统波动影响。原任务二的静态填充 GPU 纯前向基准和云端网络计时口径不同。

原始逐次计时、验收结果与显存峰值见 results/task02_sentiment/llm_imdb/stage06/benchmark.json。

## 实测结果

| 模型 | 批量 | 填充占比 | 直接推理（条/秒） | HTTP（条/秒） | HTTP P50 / P95（ms/批） |
|---|---:|---:|---:|---:|---:|
| BERT | 1 | 0% | 62.31 | 56.69 | 16.17 / 25.00 |
| BERT | 4 | 34.9% | 50.42 | 48.15 | 88.88 / 100.71 |
| BERT | 16 | 45.6% | 45.13 | 44.74 | 356.81 / 365.23 |
| GPT-2 | 1 | 0% | 58.10 | 53.14 | 17.50 / 28.32 |
| GPT-2 | 4 | 35.7% | 44.68 | 42.76 | 97.59 / 117.91 |
| GPT-2 | 16 | 47.0% | 37.45 | 37.14 | 431.48 / 435.00 |

384 次标签比对全部一致。BERT 与 GPT-2 正类概率最大绝对差分别为 1.79×10⁻⁷、2.15×10⁻⁶。9 项非法输入均返回 422。双模型常驻情况下 PyTorch 峰值 allocated 为 1420.83 MiB，reserved 为 1628 MiB。

在这组未按长度排序的影评上，批量 16 的近半数位置用于填充，批处理的吞吐量低于单条模式。填充是可能原因之一，尚未通过等长分桶对照分离其影响。课堂交互演示建议使用单条接口。
