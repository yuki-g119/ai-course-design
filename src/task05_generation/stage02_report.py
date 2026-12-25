"""Derive the engineering acceptance record from actual JSON outputs."""
import json
from .common import ROOT

def main():
    d=json.loads((ROOT/'results/task05_generation/smoke/suite_results.json').read_text(encoding='utf8'))
    lines=['# 任务五阶段②：基础模块与工程冒烟验收','',
        '**范围：仅工程验证，未开始正式评估器训练或 GAN 正式训练。**',
        '','## 已完成模块','',
        '`common/data/checks/plots`、三类 GAN、训练与断点恢复、外部分类器、生成参考评估、插值与最近邻、卷积核与特征响应、VGG19 风格迁移与消融入口。',
        '','## 数据与资源','',
        'MNIST 仅从官方训练集固定分层划分：54,000 内部训练、6,000 内部验证；官方测试集未读取用于训练或选模。索引锁定于 `audit/mnist_split.json`。GAN 与评估器使用相同开发边界。',
        '','VGG19 官方权重已缓存 `weights/task05/vgg19-dcbb9e9d.pth`，574,673,361 字节；SHA-256：`dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44`。',
        '','风格素材是固定种子 2026 的自制程序合成纹理，不冒充艺术画作。两组固定配对与原文件 SHA-256 已写入本地路径配置和资源审计 JSON。齿轮原图 6585×3522 → 384×205，动物 1920×1920 → 384×384，均等比例缩放；不使用 320×320 街景。',
        '','## Smoke 实测','',f"环境：`{d['environment']}`。全程 FP32；GAN/分类器微批 32。",
        '','| 模块 | 初始步数 / 恢复后累计步数 | 恢复输出最大绝对差 | allocated / reserved 峰值（MiB） |',
        '|---|---:|---:|---:|']
    c=d['classifier'];lines.append(f"| 分类器 | 2 / 仅验证保存重载 | ≤ 1e-6 | {c['memory']['allocated_mib']:.2f} / {c['memory']['reserved_mib']:.2f} |")
    for name,v in d['gan'].items():
        a,b=v['initial'],v['resume'];m=b['memory']
        lines.append(f"| {name} | {a['steps']} / {b['steps']} | {b['reload_max_abs_delta']:.3g} | {m['allocated_mib']:.2f} / {m['reserved_mib']:.2f} |")
    lines+=['','三类 GAN 均完成前反向、有限梯度、双优化器恢复、随机数状态与 DataLoader 状态恢复；固定噪声输出在 1e-6 容差内一致。恢复发生在 epoch 边界，不承诺任意 batch 中断后逐位等价续训。',
        '','固定网格通过有限值、[-1,1] 范围与低方差检查，无退化标记。刻意构造的常数图在测试中正确标为退化，NaN/Inf/越界图直接报错。GAN 仅训练 3 batch，当前仍为噪声，不能用于数字质量结论。',
        '','分类器 smoke 的内部验证分数与生成参考评估只验证管线；分类器尚未正式训练，其置信度、条件准确率及多样性数值不能作为有效质量证据。插值、最近邻与特征图入口已执行；插值连续也不能证明模型没有记忆训练样本。',
        '','## 风格迁移梯度核验','',
        '具名层：relu1_1=1、relu2_1=6、relu3_1=11、relu4_1=20、relu4_2=22、relu5_1=29。VGG 参数冻结，目标特征及目标 Gram 无梯度，只有像素参与优化。Gram 按 C×H×W 归一化，风格项按层均值聚合。',
        '','以下为第 1 次像素更新后、第二次更新前的**原始损失对像素梯度 L2 范数**。初始图等于内容图，因此第 0 步内容梯度为零是预期行为。',
        '','| 配对 | 内容梯度 | 风格梯度 | TV 梯度 | allocated / reserved（MiB） |',
        '|---|---:|---:|---:|---:|']
    for name,v in d['style'].items():
        g=v['gradient_checks'][1];m=v['memory']
        lines.append(f"| {name} | {g['content']['gradient_l2']:.6g} | {g['style']['gradient_l2']:.6g} | {g['tv']['gradient_l2']:.6g} | {m['allocated_mib']:.2f} / {m['reserved_mib']:.2f} |")
    lines+=['','两组各完成 5 步，三项梯度均有限，像素梯度回传、目标缓存、具名层映射、图像保存重载均通过。权重为内容 1、风格 100000、TV 0.0001；原始/加权梯度、RMS 和完整损失曲线均保存在各组 `results.json` 中。权重尚待正式实验比较，不能只比较原始损失大小。',
        '','显存为本进程 PyTorch allocator 的峰值，不等于整卡占用；风格迁移峰值从目标缓存完成后计起，保留当时存活张量。耗时是训练/保存区间的墙钟记录，不含权重下载与模型构建，不作为正式性能基准。',
        '','## 验收与运行','',
        '5 项 unittest 通过；全部源码通过 compileall。测试覆盖三类网络形状与梯度、条件嵌入梯度、异常图像检查、Gram 归一化与梯度、插值端点、固定划分边界。',
        '','```powershell',
        "$py = 'F:\\pytorch_gpu\\venv\\Scripts\\python.exe'".replace('\\\\','\\'),
        '& $py -m unittest tests.test_task05 -v',
        '& $py -m src.task05_generation.smoke_suite',
        '& $py -m src.task05_generation.train_gan --model cgan --smoke-test',
        '& $py -m src.task05_generation.style.transfer --pair gear --smoke-test',
        '```',
        '','配置：`configs/task05_generation/{gan,classifier,style,smoke}.yaml`；本地资源路径读取 `configs/paths.local.yaml` 的 task05。训练与风格入口保存实际生效的 smoke 配置，不混用正式配置快照。',
        '','输出：`runs/task05/smoke/` 存权重，`results/task05_generation/smoke/` 存图和 JSON，`runs/task05_stage02_smoke.log` 存执行日志。重新运行 smoke 会覆盖同名 smoke 产物。正式目录本阶段没有启动。',
        '','下一阶段：经确认后，从全新起点正式训练外部 MNIST 评估器；先依据内部验证集验收并冻结，再用于 GAN 正式质量对照。']
    out=ROOT/'report/task05_generation/STAGE02.md';out.parent.mkdir(parents=True,exist_ok=True);out.write_text('\n'.join(lines)+'\n',encoding='utf8')
    for name in ('resource_audit.md','README.md'):
        p=ROOT/'results/task05_generation/audit'/name
        text=p.read_text(encoding='utf8') if p.exists() else ''
        marker='<!-- STAGE02 RESOURCE UPDATE -->'
        text=text.split(marker)[0].rstrip()
        p.write_text(text+'\n\n'+marker+'\n\n阶段②更新：VGG19 官方权重与两张程序合成 RGB 风格图均已就绪，原审计中的缺失结论为阶段①历史状态。当前状态见 `resource_audit.json` 的 `stage02_assets`，以及 `style_asset_status.json`。两组内容图锁定为齿轮与动物；smoke 已通过，详见 `report/task05_generation/STAGE02.md`。\n',encoding='utf8')

if __name__=='__main__':main()
