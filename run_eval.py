"""run_eval.py -- frozen-policy evaluation of ONE condition (E1, E2, A1..A5) in CARLA 0.9.9 / Town03.

Run from the repo root, with CARLA already running:
    python run_eval.py --cond E1 --smoke            # 1 short episode, measures seconds per step
    python run_eval.py --cond E2 --check            # spawn traffic only, print counts, move spectator (for screenshots)
    python run_eval.py --cond E1 --episodes 5       # real run, appends to eval_logs.csv (resumable)
Uses the ORIGINAL agent.evaluate(); no original file is edited.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import sys
import csv
import time
import argparse

import yaml
import carla

from core import learning
from rl.environments.carla.tools import utils as carla_utils  # noqa: F401  (kept for debugging)
from bd_env import BDCARLAEnv, EpisodeMonitor

FIELDS = ['cond', 'seed', 'valid', 'collision', 'collision_actor', 'timesteps', 'total_reward', 'speed_kmh',
          'waypoint_dist_m', 'similarity', 'dist_m', 'low_ttc_pct', 'freeze_pct', 'retries', 'monitor_errors',
          'wall_s', 's_per_step', 'got_vehicles', 'got_peds', 'by_class', 'aggressive', 'error']


def load_cfg(path, cond):
    cfg = yaml.safe_load(open(path))
    spawn = dict(cfg['base'])
    spawn.update(cfg['conditions'][cond])
    spawn['traffic_seed'] = cfg['run']['traffic_seed']
    spawn['slow_proxy'] = cfg['run']['slow_proxy']
    return cfg['run'], spawn


def make_stage(run, spawn):
    weather = [getattr(carla.WeatherParameters, w) for w in run['weather']]
    st = learning.stage_s5(episodes=1, timesteps=run['steps'], batch_size=1, town=run['town'],
                           seed_regularization=True, stage_name=run['weights'], weather=weather,
                           aug_intensity=0.0, repeat_action=1, traffic='no', log_mode=None)
    st.env_class = BDCARLAEnv          # our traffic spawner
    st.env_args['spawn'] = spawn       # our traffic settings (replaces traffic='no')
    st.env_args['debug'] = False
    st.env_args['timeout'] = 30.0       # no pygame debug text -> faster
    return st


def done_seeds(path, cond):
    if not os.path.exists(path):
        return set()
    return {int(r['seed']) for r in csv.DictReader(open(path)) if r['cond'] == cond and r['valid'] == '1'}


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, '') for k in FIELDS})


def spectator_check(env, secs=10):
    ego = env.vehicle
    spec = env.world.get_spectator()
    t = ego.get_transform()
    f = t.get_forward_vector()
    views = {
        'chase view': carla.Transform(carla.Location(t.location.x - 14 * f.x, t.location.y - 14 * f.y,
                                                     t.location.z + 7), carla.Rotation(pitch=-20, yaw=t.rotation.yaw)),
        'top view': carla.Transform(carla.Location(t.location.x, t.location.y, t.location.z + 45),
                                    carla.Rotation(pitch=-90, yaw=t.rotation.yaw)),
    }
    for name, tr in views.items():
        print(f'[CHECK] {name}: take a screenshot of the CARLA window now (Win+Shift+S) ...')
        spec.set_transform(tr)
        t0 = time.time()
        while time.time() - t0 < secs:
            env.synchronous_context.tick(timeout=env.timeout)
    # mean speed by class after warm-up
    for _ in range(60):
        env.synchronous_context.tick(timeout=env.timeout)
    by = {}
    for a in env.world.get_actors(env.vehicles):
        v = a.get_velocity()
        by.setdefault(env.vehicle_classes[a.id], []).append(3.6 * (v.x ** 2 + v.y ** 2 + v.z ** 2) ** 0.5)
    for c, xs in by.items():
        print(f'[CHECK] class={c:10s} n={len(xs):3d} mean speed={sum(xs) / len(xs):5.1f} km/h')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', required=True)
    ap.add_argument('--episodes', type=int, default=5)
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--config', default='bd_traffic_config.yaml')
    ap.add_argument('--out', default='eval_logs.csv')
    ap.add_argument('--host', default='localhost')
    ap.add_argument('--port', type=int, default=2000)
    ap.add_argument('--traffic_seed', type=int, default=None)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    run, spawn = load_cfg(args.config, args.cond)
    if args.traffic_seed is not None:
        spawn['traffic_seed'] = args.traffic_seed
    if args.steps:
        run['steps'] = args.steps
    out = args.out
    if args.smoke:
        run['steps'], args.episodes, out = 96, 1, 'smoke_logs.csv'

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    client.load_world(run['town'])          # fresh world: removes leftovers from any earlier crash
    time.sleep(3)

    print(f'[RUN] cond={args.cond} spawn={spawn}')
    stage = make_stage(run, spawn)
    stage.init()
    env, agent = stage.env, stage.agent

    if args.check:
        env.reset()
        print('[CHECK] traffic summary:', env.traffic_summary)
        spectator_check(env)
        env.close()
        return

    mon = EpisodeMonitor(env, ttc_thr=run['ttc_threshold_s'], freeze_kmh=run['freeze_speed_kmh'])
    todo = [s for s in run['seeds'][:args.episodes] if s not in done_seeds(out, args.cond)]
    print(f'[RUN] seeds to run: {todo}')

    try:
        for seed in todo:
            row = dict(cond=args.cond, seed=seed, valid=0)
            mon.begin()
            t0 = time.time()
            try:
                res = agent.evaluate(name=f'{args.cond}-{seed}', timesteps=run['steps'], trials=1,
                                     seeds=[seed], town=None, close=False)
                wall = time.time() - t0
                n = res['timesteps'][0]
                row.update(valid=1, collision=int(res['collision_rate'][0]), timesteps=n,
                           total_reward=round(res['total_reward'][0], 2), speed_kmh=round(res['speed'][0], 3),
                           waypoint_dist_m=round(res['waypoint_distance'][0], 3),
                           similarity=round(res['similarity'][0], 3), wall_s=round(wall, 1),
                           s_per_step=round(wall / max(n, 1), 3))
                row.update(mon.result())
                ts = getattr(env, 'traffic_summary', {})
                row.update(got_vehicles=ts.get('got_vehicles', ''), got_peds=ts.get('got_peds', ''),
                           by_class=str(ts.get('by_class', '')), aggressive=ts.get('aggressive', ''))
                print(f'[RUN] {args.cond} seed={seed}: {n} steps, collision={row["collision"]}, '
                      f'{row["s_per_step"]} s/step')
            except Exception as e:                      # keep going; the row stays valid=0
                row['error'] = repr(e)[:200]
                print('[RUN] episode failed:', row['error'])
            append_row(out, row)
    finally:
        try:
            env.close()
        except Exception as e:
            print('[RUN] close error:', e)


if __name__ == '__main__':
    main()
