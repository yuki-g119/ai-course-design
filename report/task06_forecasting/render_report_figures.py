"""Re-export existing plots at 300 DPI without altering sealed evidence."""
import inspect,textwrap,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.task06_forecasting import monthly_summary as monthly
from src.task06_forecasting import plots as hourly
from src.task06_forecasting.common import ROOT,RESULTS
HERE=Path(__file__).resolve().parent;destination=HERE/'figures'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
protected=list((RESULTS/'figures').rglob('*.png'))+[RESULTS/'electricity/historical_figures_seal.json']
before={str(p.relative_to(ROOT)):sha(p) for p in protected}
# Execute only the original monthly drawing block, excluding all result writers.
source=inspect.getsource(monthly.main)
block=textwrap.dedent(source[source.index('    figures=RESULTS/'):])
block=block.replace("figures=RESULTS/'figures/monthly'","figures=destination/'monthly'")
block=block.replace('dpi=220','dpi=300,bbox_inches="tight"')
namespace=dict(monthly.__dict__,destination=destination,cfg=monthly.settings(),directory=RESULTS/'monthly')
exec(compile(block,'monthly_original_drawing_block','exec'),namespace)
# Reuse unchanged hourly drawing logic; replace output and suppress seal writes.
hourly.FIG=destination/'electricity';hourly.FIG.mkdir(parents=True,exist_ok=True)
def finish(fig,name):
    fig.savefig(hourly.FIG/f'{name}.png',dpi=300,bbox_inches='tight');plt.close(fig)
hourly.finish=finish;hourly.save=lambda *args,**kwargs:None
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
hourly.history_plots();hourly.post_blind()
assert all(sha(ROOT/p)==h for p,h in before.items())
from PIL import Image
files=[]
for p in sorted(destination.rglob('*.png')):
    with Image.open(p) as im:
        assert all(abs(v-300)<.1 for v in im.info['dpi'])
        files.append({'file':p.relative_to(HERE).as_posix(),'size':list(im.size),'dpi':im.info['dpi'],'sha256':sha(p)})
(HERE/'figure_export_audit.json').write_text(json.dumps({'sealed_figures_unchanged':True,'protected_sha256':before,'exports':files},indent=2),encoding='utf8')
print('Report-only 300 DPI exports:',len(files))
