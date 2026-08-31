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
from mira_prm.environments.missions import generate_mission
from mira_prm.experiments_common import mission_result_row, run_mission, save_rows


def run(mode='quick'):
    cfg=ExperimentConfig(mode=mode); env=get_bess_map('cross_zone')
    patterns=['clustered','distributed','cross_zone','alternating']
    rows=[]
    for pattern in patterns:
        for mid in range(cfg.n_missions):
            mission=generate_mission(env,8,pattern,cfg.seed_base+4000+100*patterns.index(pattern)+mid,mid)
            for s in range(cfg.n_seeds):
                seed=cfg.seed_base+5000+1000*patterns.index(pattern)+10*mid+s
                algorithms=algorithms_for('exp4_target_distribution')
                random.Random(seed+104729).shuffle(algorithms)
                for execution_rank, alg in enumerate(algorithms, 1):
                    r=run_mission(alg,env.grid,mission.route_points,cfg.planner,seed)
                    rows.append(mission_result_row(r,experiment='exp4',mode=mode,map='cross_zone',pattern=pattern,n_targets=8,mission_id=mid,seed=s,baseline_role=BASELINES[alg].role,execution_rank=execution_rank,comparison_scope='configured_profile_distribution'))
    return save_rows(rows,Path(cfg.results_root)/'exp4_target_distribution'/'raw.csv')

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['quick','paper'],default='quick'); a=ap.parse_args(); run(a.mode)
