"""补充训练完成后执行评价、计时与报告；GPU任务顺序运行。"""
import subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    if not (ROOT/'runs/task01/swin_t_pilot/summary.json').exists():
        raise RuntimeError('请先完成Swin-T训练，避免训练干扰计时')
    subprocess.run([sys.executable,'-m','src.task01_classification.train','--config','configs/task01_classification/padding.yaml'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-m','src.task01_classification.evaluate'],cwd=ROOT,check=True)
    from src.task01_classification import benchmark,analyze,report,polish_figures
    result=ROOT/'results/task01_classification/metrics'
    current={r['experiment']:r for r in json.loads((result/'comparison.json').read_text())}
    for original in json.loads((result/'initial_comparison.json').read_text()):
        for metric in ['test_accuracy','test_macro_f1']:
            if abs(current[original['experiment']][metric]-original[metric])>1e-12:
                raise RuntimeError('初版模型指标发生变化，需排查评价回归')
    for row in json.loads((result/'comparison.json').read_text()):
        name=row['experiment']; config=json.loads((ROOT/'runs/task01'/name/'config.json').read_text(encoding='utf-8'))
        for batch in [1,16]:
            sys.argv=['benchmark','--experiment',name,'--model',config['experiment']['model'],'--batch-size',str(batch)]
            benchmark.main()
    analyze.main(); polish_figures.main(); report.main()
    from src.task01_classification.submission import validate
    print(validate(result/'test.csv',range(360)))
    print('Task 1 extended results and report source ready.',flush=True)

if __name__=='__main__': main()
