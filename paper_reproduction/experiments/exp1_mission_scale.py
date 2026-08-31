from __future__ import annotations

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import random

from mira_prm.baselines import BASELINES, algorithms_for
from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.missions import nested_missions
from mira_prm.experiments_common import mission_result_row, run_mission, save_rows


def run(mode='quick'):
    cfg=ExperimentConfig(mode=mode)
    # Use the same target counts on every map to isolate mission-scale effects.
    common_target_counts=[2,4,6,8]
    map_counts={name:list(common_target_counts) for name in ('regular','cross_zone','bottleneck')}
    rows=[]
    for map_index,(map_name,target_counts) in enumerate(map_counts.items()):
        env=get_bess_map(map_name)
        for mid in range(cfg.n_missions):
            missions=nested_missions(env,target_counts,'cross_zone',cfg.seed_base+1000*map_index+mid,mid)
            for n in target_counts:
                mission=missions[n]
                for seed_i in range(cfg.n_seeds):
                    seed=cfg.seed_base+100000*map_index+100*mid+seed_i
                    order=algorithms_for('exp1_mission_scale')
                    random.Random(seed+7919*n).shuffle(order)
                    for execution_rank, alg in enumerate(order, 1):
                        r=run_mission(alg,env.grid,mission.route_points,cfg.planner,seed)
                        rows.append(mission_result_row(r,experiment='exp1',mode=mode,map=map_name,n_targets=n,pattern='cross_zone',mission_id=mid,seed=seed_i,baseline_role=BASELINES[alg].role,execution_rank=execution_rank,comparison_scope='configured_profile_mission_scale'))
    out=Path(cfg.results_root)/'exp1_mission_scale'/'raw.csv'
    return save_rows(rows,out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['quick','paper'],default='quick'); a=ap.parse_args(); run(a.mode)
