"""Draw the original three-seed LDR teacher–student transition figure."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/frozen_diagnostics'
STATES = ('00', '01', '10', '11')
NAMES = ('Both miss', 'Specialist only', 'Joint only', 'Both hit')
REGIONS = (('PNW', 'PNW Historical · S', 21608), ('CRLBD', 'CRLBD Temporal · P', 34609))


def read(name):
    with (DATA / name).open(encoding='utf8',newline='') as handle:
        return [row for row in csv.DictReader(handle) if row['seed'] == 'mean']


def panel_label(ax, letter):
    ax.text(-.04,1.13,letter,transform=ax.transAxes,ha='right',va='bottom',
            fontweight='bold',fontsize=9)


def draw(destination):
    mpl.rcParams.update({'font.family':'sans-serif',
        'font.sans-serif':['Arial','DejaVu Sans'],'svg.fonttype':'none','pdf.fonttype':42,
        'font.size':7,'axes.linewidth':.65,'figure.facecolor':'white','savefig.facecolor':'white'})
    fig, axes = plt.subplots(2,2,figsize=(158/25.4,103/25.4),
        gridspec_kw={'width_ratios':[1,1.22]})
    fig.subplots_adjust(left=.20,right=.96,top=.87,bottom=.13,hspace=.70,wspace=.58)
    cmap=mpl.colormaps['Blues']
    for i, (domain, title, n) in enumerate(REGIONS):
        left, right = axes[i]
        totals = read(f'{domain}_transitions.csv')
        lookup={(r['teacher_state'],r['student_state']):float(r['value']) for r in totals}
        matrix=np.array([[lookup[a,b] for b in STATES] for a in STATES])
        np.testing.assert_allclose(matrix.sum(axis=1),100,atol=1e-9,rtol=0)
        left.imshow(matrix, vmin=0,vmax=100,cmap=cmap,aspect='auto',interpolation='none')
        left.set_xticks(range(4),STATES)
        left.set_yticks(range(4),NAMES)
        left.set_xlabel('Student hit state (row %)')
        left.set_xticks(np.arange(-.5,4,1),minor=True)
        left.set_yticks(np.arange(-.5,4,1),minor=True)
        left.grid(which='minor',color='white',linewidth=.85)
        left.tick_params(axis='both',which='both',length=0,pad=3)
        for spine in left.spines.values():
            spine.set_visible(False)
        for row in range(4):
            for col in range(4):
                value=matrix[row,col]
                left.text(col,row,f'{value:.1f}',ha='center',va='center',
                          color='white' if value>=56 else '#162738')
        left.set_title(f'{title}  |  n = {n:,}',loc='left',fontweight='bold',pad=8)
        for tick in left.get_yticklabels():
            if tick.get_text()=='Specialist only':
                tick.set_fontweight('bold')
        panel_label(left,'ac'[i])

        by_state={r['group']:r for r in read(f'{domain}_inheritance.csv') if r['metric']=='net_pp'}
        right.axvline(0,color='#84909a',linewidth=.8,zorder=1)
        right.set_yticks(range(4),STATES)
        for j,state in enumerate(STATES):
            r=by_state[state]
            v,lo,hi=(float(r[k]) for k in ('value','lo95','hi95'))
            color='#145c86' if v>=0 else '#ab4c37'
            right.errorbar(v,j,xerr=[[v-lo],[hi-v]],fmt='D' if state=='01' else 'o',
                           color=color,markersize=4.6 if state=='01' else 3.7,
                           linewidth=1.2,capsize=2.2,zorder=3)
            right.text(max(.055,hi+.065),j,f'{v:+.2f}',va='center',ha='left',color=color,fontsize=6.7)
        right.set_ylim(3.5,-.5)
        right.set_xlim(-.42,2.02)
        right.set_xticks([-.25,0,.5,1,1.5],['−0.25','0','0.5','1.0','1.5'])
        right.set_xlabel('Contribution to raw gain (pp)')
        right.set_title('Student net gain by teacher state',loc='left',fontweight='bold',pad=8)
        right.spines[['top','right','left']].set_visible(False)
        right.tick_params(axis='y',length=0,pad=4)
        right.tick_params(axis='x',length=2.5)
        right.set_axisbelow(True)
        right.grid(axis='y',color='#e7edf2',linewidth=.6)
        panel_label(right,'bd'[i])
    destination.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('.pdf','.svg','.png'):
        fig.savefig(destination.with_suffix(ext),dpi=450)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'generated/fig_teacher_student_transitions')
    draw(parser.parse_args().out)
