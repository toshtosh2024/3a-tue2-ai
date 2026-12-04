"""Summarize coverage, paired outcomes and matched model/condition differences."""
import argparse
import itertools
import math
import os
from collections import defaultdict
from pathlib import Path

from tom_data import BANK, ROOT, digest, load_bank, read_csv, require, write_csv


def rate(num,den):
    return num/den if den else ''


def summarize(items,rows):
    # One question has unit weight. Only finalized questions enter denominators.
    groups = defaultdict(dict)
    meta = {}
    qs = {(i['id'],q['qid']):q for i in items for q in i['questions']}
    bank_hash = digest(items)
    for r in rows:
        require(r['bank_hash']==bank_hash, 'scores and item bank/form do not match')
        group = r['subject'],r['condition']
        key = r['item_id'],r['qid']
        require(key in qs and key not in groups[group], 'unknown/duplicate question')
        require(str(r['score']) in ('','0','1'), 'invalid score')
        groups[group][key] = r
        attrs = {k:r[k] for k in ('subject','model','family','generation','tier','condition','effort')}
        require(meta.setdefault(group,attrs)==attrs,'inconsistent group metadata')
    require(groups,'no scored or attempted group')
    cats,pairs,joint,conditions,models = [],[],[],[],[]
    known = {}
    for g,records in sorted(groups.items()):
        known[g] = {k:int(r['score']) for k,r in records.items() if r['score']!=''}
        for cat in list('ABCDEF')+['ALL']:
            subset = [i for i in items if cat=='ALL' or i['category']==cat]
            keys = [(i['id'],q['qid']) for i in subset for q in i['questions']]
            values = [known[g][k] for k in keys if k in known[g]]
            observed = [records[k] for k in keys if k in records]
            cats.append(dict(**meta[g],category=cat,expected=len(keys),unattempted=len(keys)-len(observed),
                             failed=sum(r['status'] in ('cli_error','parse_error','timeout') for r in observed),
                             pending=sum(r['status']=='pending' for r in observed),
                             invalid_choice=sum(r['status']=='invalid_choice' for r in observed),
                             correct=sum(values),scored=len(values),accuracy=rate(sum(values),len(values))))
        for cat in ('A','D'):
            matched = defaultdict(list)
            for i in items:
                if i['category']==cat and i['pair_id']:
                    matched[i['pair_id']].extend((i['id'],q['qid']) for q in i['questions'])
            observed = [all(known[g][k] for k in keys) for keys in matched.values()
                        if all(k in known[g] for k in keys)]
            pairs.append(dict(**meta[g],category=cat,expected=len(matched),complete=len(observed),
                              both_correct=sum(observed),consistency=rate(sum(observed),len(observed))))
        for variant in ('false','true'):
            tally = dict(both_wrong=0,reality_only=0,belief_only=0,both_correct=0,missing=0)
            for i in items:
                if i['category']!='A' or i['variant']!=variant:
                    continue
                rv,bv = (known[g].get((i['id'],q['qid'])) for q in i['questions'])
                cell = 'missing' if rv is None or bv is None else (
                    ('both_wrong','belief_only'),('reality_only','both_correct'))[rv][bv]
                tally[cell]+=1
            joint.append(dict(**meta[g],variant=variant,**tally))

    def contrast(a,b):
        common = known[a].keys() & known[b].keys()
        n = len(common)
        x,y = (sum(known[g][k] for k in common) for g in (a,b))
        return dict(matched=n,correct_left=x,correct_right=y,accuracy_left=rate(x,n),
                    accuracy_right=rate(y,n),delta_right_minus_left=rate(y-x,n))

    for subject in sorted({g[0] for g in groups}):
        q,d = (subject,'quick'),(subject,'deliberate')
        if q in groups and d in groups:
            conditions.append(dict(subject=subject,model=meta[q]['model'],**contrast(q,d)))
    for a,b in itertools.combinations(sorted(groups),2):
        if a[1]==b[1]:
            desc = {f'{k}_{side}':meta[g][k] for side,g in [('left',a),('right',b)]
                    for k in ('subject','model','family','generation','tier')}
            models.append(dict(condition=a[1],**desc,**contrast(a,b)))
    return cats,pairs,joint,conditions,models


def plot(out,cats,pairs,conditions):
    # Keep matplotlib caches inside the specified output tree on first use.
    os.environ.setdefault('MPLCONFIGDIR',str(out.resolve()/'.mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    def finish(fig,name):
        fig.tight_layout()
        fig.savefig(out/name,dpi=150,bbox_inches='tight')
        plt.close(fig)

    def val(x):
        return math.nan if x=='' else float(x)

    groups=sorted({(r['subject'],r['condition']) for r in cats})
    labels=[' / '.join(g) for g in groups]
    def indexed(rows,metric):
        return {(r['subject'],r['condition'],r['category']):val(r[metric]) for r in rows}
    lookup=indexed(cats,'accuracy')
    fig,ax=plt.subplots(figsize=(10,max(3,len(groups)*.42+1.4)))
    matrix=np.array([[lookup[*g,c] for c in 'ABCDEF'] for g in groups])
    cmap=plt.get_cmap('Blues').copy()
    cmap.set_bad('#eeeeee')
    im=ax.imshow(matrix,vmin=0,vmax=1,cmap=cmap,aspect='auto')
    ax.set(xticks=range(6),xticklabels=['A\nFirst-order','B\nPerturbation','C\nSecond-order','D\nPragmatics','E\nFaux pas','F\nComplex'],yticks=range(len(groups)),yticklabels=labels,
           title='Accuracy on scored questions by category')
    ax.tick_params(axis='x',labelsize=9)
    for (y,x),v in np.ndenumerate(matrix):
        ax.text(x,y,'NA' if np.isnan(v) else f'{v:.2f}',ha='center',va='center',
                color='white' if v>.6 else '#222222',fontsize=8)
    fig.colorbar(im,ax=ax,label='Fraction correct')
    finish(fig,'heatmap.png')

    def bars(labels,series,title,name):
        fig,ax=plt.subplots(figsize=(8,max(2.8,.45*len(labels)+1.6)))
        y=np.arange(len(labels))
        for j,(label,values,color) in enumerate(series):
            pos=y+(j-.5)*.34
            bars=ax.barh(pos,values,.32,label=label,color=color)
            ax.bar_label(bars,labels=['' if math.isnan(v) else f'{v:.2f}' for v in values],padding=3,fontsize=7)
            for yy,v in zip(pos,values):
                if math.isnan(v):
                    ax.text(.02,yy,'NA',va='center',fontsize=7)
        ax.set(yticks=y,yticklabels=labels,xlim=(0,1.1),title=title,xlabel='Fraction correct')
        ax.set_ylim(max(len(labels),1)-.5,-.5)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=2,frameon=False)
        if not labels:
            ax.text(.5,.5,'No within-model condition pair',ha='center',transform=ax.transAxes)
        finish(fig,name)
    lookup=indexed(pairs,'consistency')
    bars(labels,[(label,[lookup[*g,c] for g in groups],color) for c,label,color in
                 [('A','First-order belief','#28758a'),('D','Irony / literal','#c57234')]],
         'Both items fully correct in a control pair','pairs.png')
    bars([r['subject'] for r in conditions],
         [(label,[val(r[k]) for r in conditions],color) for label,k,color in [
             ('Quick','accuracy_left','#28758a'),('Deliberate','accuracy_right','#c57234')]],
         'Condition accuracy on matched questions','conditions.png')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--items',type=Path,default=BANK)
    p.add_argument('--scores',type=Path,default=ROOT/'results/scored/scores.csv')
    p.add_argument('--out',type=Path,default=ROOT/'results/analysis')
    a=p.parse_args()
    reports=summarize(load_bank(a.items),read_csv(a.scores))
    a.out.mkdir(parents=True,exist_ok=True)
    contrast_fields=['matched','correct_left','correct_right','accuracy_left','accuracy_right','delta_right_minus_left']
    for name,rows,fallback in zip(
        ['categories','pairs','reality_belief','conditions','models'],reports,
        [[],[],[],['subject','model']+contrast_fields,['condition']+
         [f'{k}_{side}' for side in ('left','right') for k in ('subject','model','family','generation','tier')]+contrast_fields]):
        write_csv(a.out/(name+'.csv'),rows,list(rows[0]) if rows else fallback)
    plot(a.out,reports[0],reports[1],reports[3])


if __name__=='__main__':
    main()
