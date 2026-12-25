"""数据生成、语法检查与本地 Tectonic 编译，不运行任何实验。"""
import os
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'report/task07_fewshot'
TECTONIC=Path('C:/Users/lenovo/AppData/Local/Programs/Tectonic/tectonic.exe')

def main():
    for module in ['summarize','report_figures']:
        subprocess.run([sys.executable,'-B','-m',f'src.task07_fewshot.{module}'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-m','py_compile','src/task07_fewshot/appendix_core.py'],cwd=ROOT,check=True)
    cache=REPORT/'build/fontconfig-cache';cache.mkdir(parents=True,exist_ok=True)
    config=REPORT/'build/fonts.conf'
    config.write_text('<?xml version="1.0"?><fontconfig><dir>'+escape('C:/Windows/Fonts')+'</dir><cachedir>'+escape(cache.as_posix())+'</cachedir></fontconfig>',encoding='utf-8')
    env=os.environ.copy();env['FONTCONFIG_FILE']=str(config);env['PYTHONUTF8']='1'
    result=subprocess.run([str(TECTONIC),'--keep-logs','main.tex'],cwd=REPORT,env=env,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    (REPORT/'build_console.log').write_text(result.stdout,encoding='utf-8')
    if result.returncode:raise RuntimeError('编译失败，参见 build_console.log')
    subprocess.run([sys.executable,'-B',str(ROOT/'scripts/check_task07_report.py')],cwd=ROOT,check=True)
    print('PDF compiled successfully')

if __name__=='__main__':main()
