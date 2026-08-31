"""Export condition-specific development summaries and paired holdout plot data."""
from pathlib import Path
import hashlib
from io import BytesIO
import json
import math
import os
import tempfile
import sys
from xml.etree import ElementTree
import zlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.analyze_exp1_8_paper import EXPERIMENTS, _analysis_frame, _mission_level

OUT = ROOT / 'results' / 'comparison_exports'
COLORS = {'baseline': '#7A8492', 'proposed': '#C05C39'}
LABELS = {
 'seed_success_rate': 'Seed success rate', 'robust_success': 'Robust mission success',
 'total_planning_time': 'Planning time (s)', 'total_online_time': 'Online time (s)',
 'mean_reference_ratio': 'Path / reference ratio', 'late_reference_ratio': 'Late path / reference ratio',
 'total_nodes_added': 'Added nodes', 'intervention_fraction': 'Intervention fraction',
 'added_nodes': 'Added nodes', 'event_total_time': 'Event time (s)',
 'repair_wall_time': 'Repair time (s)', 'event_reference_ratio': 'Event path / reference ratio',
 'postchange_mean_reference_ratio': 'Post-change path / reference ratio',
 'repair_nodes_added': 'Repair added nodes', 'collision_checks': 'Collision checks',
 'mean_turn_count': 'Turn count', 'mean_min_clearance': 'Minimum clearance (cells)',
}

def _validate_png(payload, name):
    if not payload.startswith(b'\x89PNG\r\n\x1a\n'):
        raise RuntimeError(f'{name}: invalid PNG signature')
    offset = 8
    found_iend = False
    while offset + 12 <= len(payload):
        length = int.from_bytes(payload[offset:offset + 4], 'big')
        end = offset + length + 12
        if end > len(payload):
            raise RuntimeError(f'{name}: truncated PNG chunk')
        chunk_type = payload[offset + 4:offset + 8]
        chunk_data = payload[offset + 8:offset + 8 + length]
        expected_crc = int.from_bytes(payload[offset + 8 + length:end], 'big')
        actual_crc = zlib.crc32(chunk_type)
        actual_crc = zlib.crc32(chunk_data, actual_crc) & 0xffffffff
        if actual_crc != expected_crc:
            raise RuntimeError(f'{name}: invalid PNG checksum')
        offset = end
        if chunk_type == b'IEND':
            found_iend = True
            break
    if not found_iend:
        raise RuntimeError(f'{name}: missing PNG end marker')


def _validate_render(payload, extension, name):
    if not payload:
        raise RuntimeError(f'{name}: empty figure file')
    if extension == 'png':
        _validate_png(payload, name)
    elif extension == 'pdf':
        if not payload.startswith(b'%PDF-') or b'%%EOF' not in payload[-1024:]:
            raise RuntimeError(f'{name}: incomplete PDF file')
    elif extension == 'svg':
        try:
            ElementTree.fromstring(payload)
        except ElementTree.ParseError as exc:
            raise RuntimeError(f'{name}: invalid SVG file') from exc


def _write_atomic(path, payload, extension):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='wb', dir=path.parent, prefix=f'.{path.name}.',
            suffix='.tmp', delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _validate_render(temporary.read_bytes(), extension, temporary.name)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save(fig, dest):
    try:
        for ext in ('png', 'pdf', 'svg'):
            with BytesIO() as buffer:
                fig.savefig(
                    buffer, format=ext, dpi=220, bbox_inches='tight'
                )
                payload = buffer.getvalue()
            target = dest.with_suffix('.' + ext)
            _validate_render(payload, ext, target.name)
            _write_atomic(target, payload, ext)
    finally:
        plt.close(fig)


def development():
    inventory = []
    for exp in EXPERIMENTS:
        source = ROOT / 'results' / exp / 'raw.csv'
        raw = pd.read_csv(source, low_memory=False)
        if set(raw['mode']) != {'paper'}:
            raise ValueError(f'{exp}: full paper-profile data required')
        frame, conditions, rule = _analysis_frame(exp, raw)
        mission = _mission_level(exp, frame, conditions)
        dest = OUT / exp
        dest.mkdir(parents=True, exist_ok=True)
        mission.to_csv(dest / 'mission_level.csv', index=False)
        metrics = [m for m in LABELS if m in mission]
        long = mission.melt(id_vars=conditions+['algorithm','mission_id','planner_seeds'],
                            value_vars=metrics, var_name='metric', value_name='value')
        long['value'] = pd.to_numeric(long['value'], errors='coerce').replace([np.inf,-np.inf],np.nan)
        long.to_csv(dest / 'raincloud_long.csv', index=False)
        rows = []
        for key, g in long.groupby(conditions+['algorithm','metric'], dropna=False, sort=True):
            row = dict(zip(conditions+['algorithm','metric'],key))
            vals = g.value.dropna()
            row.update(n_total=len(g), n_valid=len(vals), n_missing=len(g)-len(vals),
                       mean=vals.mean(), median=vals.median(), sd=vals.std(ddof=1),
                       q25=vals.quantile(.25), q75=vals.quantile(.75),
                       minimum=vals.min(), maximum=vals.max())
            rows.append(row)
        summary=pd.DataFrame(rows)
        summary.to_csv(dest/'summary.csv',index=False)
        varying=[c for c in conditions if mission[c].nunique(dropna=False)>1]
        for metric in metrics:
            data=summary[summary.metric.eq(metric)]
            groups=list(data.groupby(varying,dropna=False)) if varying else [('All missions',data)]
            cols=min(3,len(groups)); nrows=math.ceil(len(groups)/cols)
            fig,axs=plt.subplots(nrows,cols,figsize=(5.1*cols,4.1*nrows),squeeze=False)
            for ax,(key,g) in zip(axs.flat,groups):
                g=g.sort_values('algorithm'); y=np.arange(len(g))
                ax.barh(y,g['mean'],color=[COLORS['proposed'] if 'MIRA' in a else COLORS['baseline'] for a in g.algorithm],height=.62)
                ax.set_yticks(y,labels=g.algorithm,fontsize=8)
                ax.invert_yaxis();ax.set_xlabel(LABELS[metric],fontsize=9)
                title='; '.join(f'{c}={v}' for c,v in zip(varying,key if isinstance(key,tuple) else (key,))) if varying else 'All missions'
                ax.set_title(title,fontsize=9)
                ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
                ax.spines[['top','right']].set_visible(False)
                if metric in ('seed_success_rate','robust_success','intervention_fraction'): ax.set_xlim(0,1.05)
                ax.text(1,.0,'Valid n: '+', '.join(str(int(x)) for x in g.n_valid),transform=ax.transAxes,ha='right',va='bottom',fontsize=6,color='#555555')
            for ax in list(axs.flat)[len(groups):]:ax.set_visible(False)
            fig.suptitle(f'{exp.split("_")[0].capitalize()} — {LABELS[metric]}',fontsize=13)
            fig.tight_layout(rect=(0,.025,1,.97))
            fig.text(.5,.008,'Descriptive mission means; conditions shown separately. Missing outcomes are not zero.',ha='center',fontsize=8)
            save(fig,dest/metric)
        inventory.append(dict(experiment=exp,raw_rows=len(raw),mission_rows=len(mission),
                              metrics=len(metrics),source=source.relative_to(ROOT).as_posix(),
                              sha256=hashlib.sha256(source.read_bytes()).hexdigest(),aggregation=rule))
    pd.DataFrame(inventory).to_csv(OUT/'data_inventory.csv',index=False)


def holdout():
    source=ROOT/'results/exp9_confirmation/confirmation/analysis_map_mission/pairwise_mission_effects.csv'
    p=pd.read_csv(source)
    dest=OUT/'paper_plot_data';dest.mkdir(parents=True,exist_ok=True)
    p.to_csv(dest/'paired_mission_values.csv',index=False)
    metrics={
      'success_rate':('mission_success_rate_baseline','mission_success_rate_mira','Success rate',1),
      'wall_time':('median_wall_baseline_common_seconds','median_wall_mira_common_seconds','Common-success time (s)',1),
      'par2':('mean_par2_baseline_seconds','mean_par2_mira_seconds','PAR-2 time (s)',1),
    }
    rows=[]
    for metric,(bc,mc,label,scale) in metrics.items():
        for baseline,g in p.groupby('baseline',sort=False):
            valid=g[[bc,mc]].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan).notna().all(axis=1)
            q=g.loc[valid]
            rows.append(dict(metric=metric,baseline=baseline,baseline_value=q[bc].mean(),mira_value=q[mc].mean(),
                             n_missions=len(q),n_maps=q.map_hash.nunique(),
                             aggregation='mean of paired mission values',baseline_column=bc,mira_column=mc))
    dumb=pd.DataFrame(rows);dumb.to_csv(dest/'dumbbell_summary.csv',index=False)
    fig,axs=plt.subplots(3,1,figsize=(7.2,6.2))
    order=['PRM','PRM*','LE-HG-PRM']
    for ax,(metric,(_,_,label,_)) in zip(axs,metrics.items()):
        d=dumb[dumb.metric.eq(metric)].set_index('baseline').loc[order]
        for i,(baseline,row) in enumerate(d.iterrows()):
            ax.plot([row.baseline_value,row.mira_value],[i,i],color='#BBC0C7',lw=2)
            ax.scatter(row.baseline_value,i,c=COLORS['baseline'],s=40,zorder=3)
            ax.scatter(row.mira_value,i,c=COLORS['proposed'],s=40,zorder=3)
        ax.set_yticks(range(3),labels=[f'{b} (n={int(d.loc[b,"n_missions"])})' for b in order],fontsize=9)
        ax.invert_yaxis();ax.set_xlabel(label);ax.margins(y=.3,x=.2)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15)
    axs[0].scatter([],[],c=COLORS['baseline'],label='Comparator');axs[0].scatter([],[],c=COLORS['proposed'],label='MIRA-PRM')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.9));save(fig,dest/'Fig3_holdout_dumbbell')
    effect_fields={'speed_effect_pct':'Common-success time improvement (%)','path_effect_pct':'Common-success path improvement (%)'}
    q=p.copy()
    q['par2_effect_pct']=100*(q.mean_par2_baseline_seconds-q.mean_par2_mira_seconds)/q.mean_par2_baseline_seconds
    effect_fields['par2_effect_pct']='PAR-2 improvement (%)'
    ids=['baseline','map_family','map_seed','map_hash','mission_id','mission_seed','route_hash','n_seed_pairs','n_common_success_seeds']
    cloud=q.melt(id_vars=ids,value_vars=list(effect_fields),var_name='metric',value_name='value')
    cloud['value']=pd.to_numeric(cloud.value,errors='coerce').replace([np.inf,-np.inf],np.nan)
    cloud['included']=cloud.value.notna()
    cloud.to_csv(dest/'raincloud_paired_effects.csv',index=False)
    fig,axs=plt.subplots(3,1,figsize=(7.2,6.7));rng=np.random.default_rng(20260907)
    for ax,(metric,label) in zip(axs,effect_fields.items()):
        ns=[]
        for i,baseline in enumerate(order):
            vals=cloud.loc[cloud.metric.eq(metric)&cloud.baseline.eq(baseline),'value'].dropna().to_numpy();ns.append(len(vals))
            if len(vals)>1 and np.ptp(vals)>0:
                viol=ax.violinplot([vals],positions=[i],vert=False,widths=.65,showextrema=False)
                for body in viol['bodies']:
                    verts=body.get_paths()[0].vertices;verts[:,1]=np.minimum(verts[:,1],i)
                    body.set_facecolor(COLORS['baseline']);body.set_alpha(.3)
            ax.boxplot([vals],positions=[i],vert=False,widths=.11,showfliers=False,patch_artist=True,
                       boxprops={'facecolor':'white','edgecolor':'#555555'},medianprops={'color':COLORS['proposed'],'linewidth':1.6})
            ax.scatter(vals,i+.17+rng.uniform(0,.12,len(vals)),s=10,c=COLORS['proposed'],alpha=.5,linewidths=0)
        ax.set_yticks(range(3),labels=[f'{b} (n={n})' for b,n in zip(order,ns)],fontsize=9)
        ax.invert_yaxis();ax.axvline(0,color='#777777',lw=.7,ls='--');ax.set_xlabel(label,fontsize=9)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.12)
    fig.tight_layout();save(fig,dest/'Fig4_holdout_raincloud')


def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'none'})
    OUT.mkdir(parents=True,exist_ok=True)
    development();holdout()
    print(f'Exported Exp.1–8 summaries and paired holdout plotting data to {OUT}')

if __name__=='__main__':main()
