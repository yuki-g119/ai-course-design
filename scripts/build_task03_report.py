"""Build the report with a local Fontconfig configuration and real checks."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'report/task03_detection'
TECTONIC = Path('C:/Users/lenovo/AppData/Local/Programs/Tectonic/tectonic.exe')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-generate', action='store_true')
    args = parser.parse_args()
    if not args.no_generate:
        subprocess.run([sys.executable, '-m', 'src.task03_detection.report'], cwd=ROOT, check=True)
    build = REPORT / 'build'
    cache = build / 'fontconfig-cache'
    cache.mkdir(parents=True, exist_ok=True)
    config = build / 'fonts.conf'
    font_dir = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    config.write_text('<?xml version="1.0"?>\n<fontconfig>\n<dir>' + escape(font_dir.as_posix()) +
                      '</dir>\n<cachedir>' + escape(cache.as_posix()) + '</cachedir>\n</fontconfig>\n', encoding='utf-8')
    env = os.environ.copy()
    env['FONTCONFIG_FILE'] = str(config)
    env['PYTHONUTF8'] = '1'
    result = subprocess.run([str(TECTONIC), '--keep-logs', 'main.tex'], cwd=REPORT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding='utf-8', errors='replace')
    (REPORT / 'build_console.log').write_text(result.stdout, encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'Tectonic exit={result.returncode}; inspect build_console.log')
    subprocess.run([sys.executable, str(ROOT / 'scripts/check_task03_report.py')], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/render_task03_report.py')], cwd=ROOT, check=True)
    print('Tectonic and report checks passed.')

if __name__ == '__main__':
    main()
