"""Create a local isolated overlay without altering the original GPU environment.

Run using the original GPU Python. Add --install to install pinned time-series
packages only into the new environment. No base pip install is performed.
"""
import argparse,importlib.metadata as metadata,json,subprocess,sys,sysconfig
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--install',action='store_true');args=parser.parse_args()
    environment=ROOT/'runs/task06_env'
    if not (environment/'Scripts/python.exe').exists():subprocess.run([sys.executable,'-m','venv',str(environment)],check=True)
    site=environment/'Lib/site-packages';site.mkdir(parents=True,exist_ok=True)
    (site/'shared_gpu_runtime.pth').write_text(sysconfig.get_paths()['purelib']+'\n',encoding='utf8')
    before={name:metadata.version(name) for name in ['torch','numpy','pandas','torchvision','scikit-learn']}
    out=ROOT/'results/task06_forecasting/audit';out.mkdir(parents=True,exist_ok=True)
    (out/'base_runtime_snapshot.json').write_text(json.dumps({'executable':sys.executable,'packages':before,'shared_site':sysconfig.get_paths()['purelib']},indent=2),encoding='utf8')
    if args.install:
        subprocess.run([str(environment/'Scripts/python.exe'),'-m','pip','install','-c',str(ROOT/'requirements/task06_constraints.txt'),
                        '-r',str(ROOT/'requirements/task06.txt'),'--report',str(out/'isolated_install_report.json')],check=True)
    assert before=={n:metadata.version(n) for n in before}
    print('Isolated environment ready:',environment)
if __name__=='__main__':main()
