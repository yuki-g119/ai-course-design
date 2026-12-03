# 复现说明

1. 准备Python 3.10及适配显卡驱动的PyTorch，先验证CUDA。
2. 按 requirements 分组安装依赖；environment-lock.txt 是当前Windows环境快照。
3. 复制 configs/paths.example.yaml 为 paths.local.yaml，配置本机数据路径。
4. 运行 scripts/prepare_data.py 获取公开数据，运行 scripts/check_data.py 盘点。
5. 各任务正式命令在该模块验证通过后补充，当前仅完成仓库与数据准备。

下载脚本从自身位置解析项目目录，不依赖终端当前目录。上学期数据需自行提供并配置。
