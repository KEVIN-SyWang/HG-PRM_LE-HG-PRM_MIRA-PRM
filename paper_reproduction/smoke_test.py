from __future__ import annotations

import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.missions import generate_mission
from mira_prm.algorithms.astar_grid import astar_grid
from mira_prm.experiments_common import run_mission
from mira_prm.geometry import path_collision_free


def main():
    cfg=ExperimentConfig(mode='quick')
    for name in ['regular','cross_zone','bottleneck','dynamic']:
        env=get_bess_map(name)
        assert env.grid[env.start] > 0, f'{name}: start blocked'
        for p in env.service_points.values():
            assert env.grid[p] > 0, f'{name}: service point blocked: {p}'
    env=get_bess_map('cross_zone')
    mission=generate_mission(env,8,'cross_zone',20260821)
    for a,b in zip(mission.route_points[:-1],mission.route_points[1:]):
        assert astar_grid(env.grid,a,b).success, f'grid disconnected: {a}->{b}'
    for alg in cfg.algorithms:
        r=run_mission(alg,env.grid,mission.route_points,cfg.planner,20260821)
        assert r.success, f'{alg} failed smoke mission'
        assert len(r.segment_results) == len(mission.route_points)-1, f'{alg}: incomplete mission'
        for q,(a,b) in zip(r.segment_results,zip(mission.route_points[:-1],mission.route_points[1:])):
            assert q.path and q.path[0] == a and q.path[-1] == b, f'{alg}: endpoint mismatch'
            assert path_collision_free(env.grid,q.path), f'{alg}: collision in returned path'
    print('SMOKE TEST PASSED')

if __name__=='__main__': main()
