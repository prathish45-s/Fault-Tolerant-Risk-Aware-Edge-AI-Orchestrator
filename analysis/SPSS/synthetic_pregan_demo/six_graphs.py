"""Render six separate demo charts from the labelled CSV."""
from pathlib import Path
from io import BytesIO
from viewer import save_viewer
from base64 import b64encode
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

root = Path(__file__).resolve().parent
data = pd.read_csv(root / 'synthetic_demo.csv')
dest = root / 'six_graphs'
dest.mkdir(exist_ok=True)
labels = ['PreGAN+ (synthetic placeholder)', 'Proposed (measured)']
assert set(data.series) == set(labels)
colors = ['#b95616', '#006e75']
names = ['Normal operation','CPU overload','Memory pressure','Network degradation','Node failure']
latency = 'mean_latency_ms'
charts = [
    ('Mean latency', latency, ' ms', 2, 'Average time per task across all five scenarios. Lower is faster.'),
    ('Response time by scenario', latency, ' ms', 2, 'Each pair shows the average time per task in one condition.'),
    ('SLA violation rate', 'sla_violation_rate_pct', '%', 2, 'Share of tasks that missed their deadline. Lower is better.'),
    ('Task migration count', 'migration_count', '', 0, 'Total task moves across 150 runs per series.'),
    ('Throughput', 'throughput_tasks_per_sec', ' tasks/s', 3, 'Average tasks processed per second. Higher is faster.'),
    ('Fault recovery time', 'recovery_time_ms', ' ms', 2, 'Average after node failure. Only runs with recorded recovery times count.')]
html = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Six graphs | Synthetic PreGAN+ demo</title>
<style>body{background:#eef2f6;margin:2% auto;max-width:950px}img{display:block;width:100%;margin-bottom:24px;break-inside:avoid}</style><body>''']
readme = ['# Six graphs for SPSS practice','',
          'Orange bars use random samples from other schedulers. Only teal bars show measured results for the proposed algorithm.','']
figures = []
with PdfPages(dest/'six_graphs.pdf') as pdf:
    for i,(title,col,unit,places,caption) in enumerate(charts,1):
        grouped = i == 2
        fig,ax = plt.subplots(figsize=(10,7 if grouped else 4))
        fig.subplots_adjust(left=.245,right=.975,top=.76 if grouped else .65,bottom=.13 if grouped else .18)
        fig.text(.035,.91,f'{i:02}   {title}',fontsize=20,weight='bold',color='#132d44')
        fig.text(.035,.83 if grouped else .80,caption,fontsize=12,color='#40556a')
        groups = list(data.groupby('scenario')) if grouped else [('all',data)]
        bars = []
        for k,(_,block) in enumerate(groups):
            for j,label in enumerate(labels):
                values = block.loc[block.series==label,col].dropna()
                value = values.sum() if i == 4 else values.mean()
                name = ['PreGAN+ (synthetic)','Proposed (measured)'][j]
                if i==6:
                    name += f'\n{len(values)} timed runs'
                bars.append((k*3+j,name,value,j))
        for y,name,value,j in bars:
            ax.barh(y,value,height=.72,color=colors[j])
            ax.annotate(f'{value:,.{places}f}{unit}',(value,y),xytext=(6,0),
                        textcoords='offset points',va='center',fontsize=12,weight='bold')
        ax.set_xlim(0,max(b[2] for b in bars)*1.32)
        ax.invert_yaxis()
        ax.axis('off')
        if grouped:
            for k,name in enumerate(names):
                ax.text(-.025,k*3+.5,name,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=12)
            ax.legend(ax.containers[:2],[b[1] for b in bars[:2]],loc='lower left',
                      bbox_to_anchor=(0,.99),ncol=2,frameon=False,fontsize=11)
        else:
            for y,name,_,j in bars:
                ax.text(-.025,y,name,transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=12,color=colors[j])
        fig.text(.035,.045,'DEMO ONLY     PreGAN+ uses random samples from other schedulers. No PreGAN+ benchmark was run.',fontsize=10,color='#83451d')
        path = dest/f'{i:02}.png'
        fig.savefig(path,dpi=160)
        pdf.savefig(fig)
        preview = BytesIO()
        fig.savefig(preview, format="png", dpi=90)
        figures.append((title, preview.getvalue()))
        plt.close(fig)
        alt = title + '. ' + ' '.join(f'{names[y//3] if grouped else ""} {n} {v:.{places}f}{unit}.' for y,n,v,j in bars)
        html.append(f'<img alt="{alt}" src="data:image/png;base64,{b64encode(path.read_bytes()).decode()}">')
        readme.append(f'![{title} — synthetic PreGAN+ demo]({path.name})\n')
(dest/'six_graphs.html').write_text('\n'.join(html+['</body></html>']))
(dest/'README.md').write_text('\n'.join(readme))
save_viewer(dest, figures)
