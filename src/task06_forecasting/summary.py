"""Human-readable stage-one summary generated from actual run artifacts."""
import json
from .common import ROOT,RESULTS,save

def main():
    def read(name):return json.loads((RESULTS/name).read_text(encoding='utf8'))
    env=read('audit/environment.json');audit=read('audit/data_audit.json');smoke=read('metrics/smoke.json');interfaces=read('metrics/interface_smoke.json');answer=read('audit/answer_metadata.json')
    report=ROOT/'report/task06_forecasting';report.mkdir(exist_ok=True)
    lines=['# 任务六第一阶段实测结果','',
        '**仅为工程Smoke Test，不是正式训练结果，也不构成模型排名。未执行Optuna搜索或最终测试集评价。**','',
        '## 环境','',f"独立环境：`{env['executable']}`。新增依赖只安装在本地时序环境，复用原GPU运行库。",'',
        '| 包 | 实际版本 |','|---|---|']
    for k,v in env['packages'].items():lines.append(f'| {k} | {v if v else "未安装"} |')
    lines+=['','## 数据与划分','',
        '| 数据集 | 原始行数 | 时间缺口 | 开发/测试（原始行） | 内部训练/验证（加工网格） |','|---|---:|---:|---|---|']
    for key,a in audit.items():
        s=read(f'splits/{key}.json');lines.append(f"| {key} | {a['rows']} | {a['missing_count']} | {s['original_row_80pct']} / {s['original_row_test_count']} | {s['internal_train_n']} / {s['internal_validation_n']} |")
    lines+=['',
        '月度开发/测试严格为115/29、260/65、1000/250。各开发部分末12个月作内部验证。小时数据先按原始行80%边界确定时间，再前向补齐内部缺口；不按加工网格重选原始边界。',
        '小时起始缺口不回填：从已有2004-05-01 01:00开始，内部12个缺口仅前向填充，`observed`标记保留。加工网格共52583行。没有赋时区，也未将春秋缺口武断归因为夏令时。','',
        '销售文件名保留课程命名，但S4248SM144NCEN实际为啤酒、葡萄酒和蒸馏酒非耐用品批发销售序列，不是全美国工业销售总量。','',
        '## 独立答案文件审计','']
    for a in answer:
        lines.append(f"`{a['file']}` / `{a['sheet']}`：工作表物理行数含表头{a['physical_rows_including_header']}，有效时间戳{a['timestamp_rows']}，空时间戳行{a.get('blank_timestamp_rows','待核查')}。目标区间唯一时间戳{a['target_unique']}，缺口{a['target_missing']}，目标值缺失/非有限单元格{a.get('target_missing_or_nonfinite_cells','待核查')}。")
    lines+=['','答案数值未用于训练、调参或本阶段误差计算。它将作为后续冻结方案后的独立最终评价真值，不能提前调参。','',
        '## 自定义最小闭环','',
        '自定义`DLinearSmoke`为单变量移动平均分解＋两个线性预测头，明确区别于第三方DLinear实现。每数据集仅5次优化器更新；小时训练窗口限于训练前缀末1440个标签位置，回看168小时、预测24小时。月度回看24、预测12。',
        '日历特征生成6列并核验，但自定义单变量模型未使用它们；小时Informer/TimesNet接口已验证已知未来日历特征的传递。','',
        '| 数据 | Naive RMSE | DLinearSmoke RMSE | 5步训练秒数 | 峰值allocated MiB | 峰值reserved MiB |','|---|---:|---:|---:|---:|---:|']
    for k,r in smoke.items():
        m=r['metrics_recomputed_from_saved_predictions'];p=r['peak_memory'];lines.append(f"| {k} | {m['naive']['rmse']:.4f} | {m['dlinear_smoke']['rmse']:.4f} | {r['train_seconds']:.4f} | {p['allocated_mib']:.2f} | {p['reserved_mib']:.2f} |")
    lines+=['','此处指标只评价单个内部验证起点，不覆盖最终测试段。五步学习不足以比较模型优劣；冷启动、极小网络和未充分预热使这些耗时不能直接外推完整训练。','',
        '## 第三方接口实测','',
        '| 数据/实际模型类 | 优化步数 | fit秒 | predict秒 | allocated MiB | reserved MiB | 重载 |','|---|---:|---:|---:|---:|---:|---|']
    for k,r in interfaces.items():lines.append(f"| {k} | {r['parameters']['max_steps']} | {r.get('fit_seconds',0):.3f} | {r.get('predict_seconds',0):.3f} | {r.get('allocated_mib',0):.2f} | {r.get('reserved_mib',0):.2f} | {r['status']} |")
    lines+=['','实际名称为LSTM、NBEATS、NHITS、DLinear、Autoformer、Informer、TimesNet。NEATS暂按NBEATS候选映射；TimeNet暂按TimesNet候选映射，不宣称是同一独立算法。准确签名和源文件位置见environment.json，全部调用参数见interface_smoke.json。','',
        '## 下一阶段所需证据','',
        '继续前先审阅本文件、data_audit.json、time_gaps.json、environment.json、smoke_verification.json及9组接口记录。正式训练步数、搜索空间和预算尚未锁定；建议先做一个模型的有限步数预算试跑，再决定完整18组月度矩阵与小预算Optuna。','',
        'MAE/RMSE/MAPE/sMAPE均在原尺度计算，MAPE/sMAPE分母下限1e-8。插补真值点不计分。预测CSV独立读回复算，时间戳与真值对齐；原始CSV哈希均未改变。']
    (report/'STAGE01_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Stage-one summary generated from measured records.')
if __name__=='__main__':main()
