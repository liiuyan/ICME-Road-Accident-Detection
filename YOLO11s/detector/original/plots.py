"""Archival PR figures from every saved threshold; no smoothing or downsampling."""
import argparse
import csv
from pathlib import Path
from common import read, write, sha

FIGURE_CONTRACT = {
    'claim': 'Show the complete precision-recall tradeoff of each frozen M0 or M1 route; no performance claim before observations exist.',
    'evidence': 'Every distinct-threshold PR CSV point, including the terminal endpoint; source CSV SHA256 recorded.',
    'archetype': 'quantitative grid of independent single-route archival panels',
    'backend': 'Python matplotlib, following the approved Python training and metric workflow',
    'exports': ['PNG 600 dpi', 'SVG editable text', 'PDF editable text'],
    'size_mm': [89, 76], 'units': 'Precision and Recall displayed as percentages',
    'statistics': 'One seed per panel, no error bars; AP non-interpolated; R1 has no continuous PR.',
    'integrity': 'No omitted observations, score threshold points, smoothing, or fabricated output.'
}


def setup():
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],
        'font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':.8,'legend.frameon':False,'figure.facecolor':'white','savefig.facecolor':'white'})
    import matplotlib.pyplot as plt
    return plt


def plots(evaluation):
    from matplotlib.ticker import PercentFormatter
    plt = setup()
    provenance = []
    for metrics_path in sorted(evaluation.glob('*/*/metrics.json')):
        metrics = read(metrics_path)
        for metric in metrics:
            route = metric['route']
            if route == 'R1':
                continue
            csv_path = metrics_path.parent/(route+'_pr.csv')
            with csv_path.open(encoding='utf-8',newline='') as stream:
                points = list(csv.DictReader(stream))
            recall = [float(r['recall']) for r in points]
            precision = [float(r['precision']) for r in points]
            fig,ax = plt.subplots(figsize=(3.5039370079,2.9921259843),layout='constrained')
            ax.step(recall,precision,where='post',linewidth=1.2,color='#386B91' if route=='M0' else '#A65C42')
            ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall (%)',ylabel='Precision (%)')
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.set_title(f"YOLO11s seed{metric['seed']}  {metric['split']} / {metric['group']}\n{route}  AP={100*metric['image_AP']:.2f}%  n={metric['n']}",fontsize=8)
            ax.grid(axis='both',alpha=.18,linewidth=.5)
            outputs = []
            for suffix in ('.png','.svg','.pdf'):
                target = csv_path.with_suffix(suffix)
                fig.savefig(target,dpi=600)
                outputs.append({'path':target.relative_to(evaluation).as_posix(),'sha256':sha(target)})
            plt.close(fig)
            provenance.append({'csv':csv_path.relative_to(evaluation).as_posix(),'csv_sha256':sha(csv_path),'points':len(points),'outputs':outputs})
    write(evaluation/'PLOT_PROVENANCE.json',{'contract':FIGURE_CONTRACT,'figures':provenance})
    return provenance


def context_curve(context):
    plt = setup()
    history = read(context/'history.json')
    fig,axes = plt.subplots(1,2,figsize=(7.2047244094,2.5590551181),layout='constrained')
    epochs = [r['epoch'] for r in history]
    axes[0].plot(epochs,[r['loss'] for r in history],color='#386B91',linewidth=1.1)
    axes[0].set(xlabel='Epoch',ylabel='Train BCE loss')
    axes[1].plot(epochs,[100*r['metrics']['f1'] for r in history],color='#A65C42',linewidth=1.1)
    axes[1].set(xlabel='Epoch',ylabel='Full validation F1 (%)')
    for ax in axes:
        ax.grid(alpha=.18,linewidth=.5)
    for suffix in ('.png','.svg','.pdf'):
        fig.savefig(context/('training_curves'+suffix),dpi=600)
    plt.close(fig)
    write(context/'CURVE_PROVENANCE.json',{'source':'history.json','sha256':sha(context/'history.json'),'epochs':len(history)})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--evaluation',type=Path)
    p.add_argument('--context',type=Path)
    a=p.parse_args()
    if a.evaluation:
        plots(a.evaluation)
    if a.context:
        context_curve(a.context)
