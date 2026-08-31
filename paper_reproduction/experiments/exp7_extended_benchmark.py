from __future__ import annotations

import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

import argparse
import random

from mira_prm.baselines import BASELINES, algorithms_for
from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.missions import generate_mission
from mira_prm.experiments_common import mission_result_row,run_mission,save_rows


def run(mode='quick'):
    cfg=ExperimentConfig(mode=mode); rows=[]
    # Cross-family benchmark uses each publication-profile budget as declared
    # in PlannerConfig.  Slower tree baselines are not given a reduced search
    # budget merely to make the proposed method look faster.
    pcfg=cfg.planner
    maps=['regular','cross_zone','bottleneck']
    n_missions=cfg.n_cross_family_missions
    n_seeds=cfg.n_cross_family_seeds
    for map_name in maps:
        env=get_bess_map(map_name)
        for mid in range(n_missions):
            mission=generate_mission(env,8,'cross_zone',cfg.seed_base+16000+mid,mid)
            for s in range(n_seeds):
                seed=cfg.seed_base+17000+1000*maps.index(map_name)+10*mid+s
                algorithms=algorithms_for('exp7_extended_benchmark')
                random.Random(seed+65537).shuffle(algorithms)
                for execution_rank, alg in enumerate(algorithms, 1):
                    r=run_mission(alg,env.grid,mission.route_points,pcfg,seed)
                    budget_semantics=(
                        'grid search expansions' if alg == 'A*' else
                        'resident roadmap nodes' if BASELINES[alg].persistent else
                        'tree iterations' if BASELINES[alg].family == 'sampling tree' else
                        'force-field iterations' if BASELINES[alg].family == 'potential field' else
                        'nodes rebuilt independently per query'
                    )
                    rows.append(mission_result_row(r,experiment='exp7',mode=mode,map=map_name,pattern='cross_zone',n_targets=8,mission_id=mid,seed=s,baseline_role=BASELINES[alg].role,execution_rank=execution_rank,comparison_scope='configured_profile_cross_family',budget_semantics=budget_semantics))
    return save_rows(rows,Path(cfg.results_root)/'exp7_extended_benchmark'/'raw.csv')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['quick','paper'],default='quick'); a=ap.parse_args(); run(a.mode)
