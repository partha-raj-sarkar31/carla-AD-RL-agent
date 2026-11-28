"""bd_env.py -- Bangladesh-inspired traffic generator + per-episode safety monitor.

New file. Does NOT modify any original source file of carla-driving-rl-agent.
Place it in the repo root (next to main.py) and import it from run_eval.py.
"""
import math
import random
import itertools

import carla

from core import CARLAEnv
from rl.environments.carla import env_utils
from rl.environments.carla.environment import CARLAEvent

CAR_EXCLUDE = ('isetta', 'carlacola', 'cybertruck', 't2')   # same exclusions as the original "safe" filter


def _pool(lib, patterns):
    out = []
    for p in patterns:
        out += list(lib.filter(p))
    return out


def build_pools(lib, slow_proxy='micro'):
    cars = [b for b in lib.filter('vehicle.*')
            if int(b.get_attribute('number_of_wheels')) == 4 and not b.id.endswith(CAR_EXCLUDE)]
    pools = {
        'car': cars,
        'motorcycle': _pool(lib, ['vehicle.harley-davidson.*', 'vehicle.kawasaki.*', 'vehicle.yamaha.*']),
        'heavy': _pool(lib, ['vehicle.carlamotors.*', 'vehicle.volkswagen.t2', 'vehicle.tesla.cybertruck']),
        'slow': _pool(lib, ['vehicle.bmw.isetta'] if slow_proxy == 'micro'
                      else ['vehicle.diamondback.*', 'vehicle.gazelle.*', 'vehicle.bh.*']),
    }
    for k, v in pools.items():
        if not v:
            print(f'[BD] WARNING: no blueprint found for class "{k}" -> falling back to passenger cars')
            pools[k] = cars
    return pools


def class_counts(n, mix):
    assert abs(sum(mix.values()) - 1.0) < 1e-6, 'mix must sum to 1'
    raw = {k: n * v for k, v in mix.items()}
    cnt = {k: int(math.floor(x)) for k, x in raw.items()}
    rem = n - sum(cnt.values())
    for k in sorted(raw, key=lambda k: raw[k] - cnt[k], reverse=True)[:rem]:
        cnt[k] += 1
    return cnt


def target_pct(cls, limit, sp, rng):
    """Traffic-Manager speed offset (percent BELOW limit) for one vehicle."""
    mode = sp['mode']
    if mode == 'pct':
        return float(sp['pct'])
    if mode == 'spread':
        target = rng.gauss(limit * (1.0 - sp['pct'] / 100.0), sp['sd_kmh'])
    elif mode == 'class':
        mu, sd = sp[cls]
        target = rng.gauss(mu, sd)
    else:
        raise ValueError(f'unknown speed mode {mode}')
    target = max(target, 3.0)
    return max(-60.0, min(95.0, 100.0 * (1.0 - target / limit)))


def _try(fn, *a):
    try:
        fn(*a)
        return True
    except (AttributeError, RuntimeError):
        return False


class BDCARLAEnv(CARLAEnv):
    """CARLAEnv with a configurable heterogeneous traffic spawner (replaces spawn_actors only)."""

    def spawn_actors(self, spawn_dict, hybrid=True, safe=True):
        cfg = spawn_dict
        rng = random.Random(cfg.get('traffic_seed', 0))
        tm = self.client.get_trafficmanager()
        tm.set_synchronous_mode(True)
        tm.set_hybrid_physics_mode(True)
        tm.global_percentage_speed_difference(30.0)
        has_offset = hasattr(tm, 'vehicle_lane_offset')
        print('[BD] TrafficManager lane-offset API available:', has_offset)

        pools = build_pools(self.world.get_blueprint_library(), cfg.get('slow_proxy', 'micro'))
        counts = class_counts(cfg['vehicles'], cfg['mix'])
        classes = [c for c, k in counts.items() for _ in range(k)]
        rng.shuffle(classes)

        points = list(self.map.get_spawn_points())
        rng.shuffle(points)

        batch = []
        for cls, sp in zip(classes, points):
            bp = rng.choice(pools[cls])
            if bp.has_attribute('color'):
                bp.set_attribute('color', rng.choice(bp.get_attribute('color').recommended_values))
            if bp.has_attribute('driver_id'):
                bp.set_attribute('driver_id', rng.choice(bp.get_attribute('driver_id').recommended_values))
            bp.set_attribute('role_name', 'autopilot')
            batch.append(carla.command.SpawnActor(bp, sp).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))

        ids, id_cls = [], {}
        for cls, resp in zip(classes, self.client.apply_batch_sync(batch, True)):
            if resp.error:
                print('[BD] spawn error:', resp.error)
            else:
                ids.append(resp.actor_id)
                id_cls[resp.actor_id] = cls
        self.vehicles = ids
        self.vehicle_classes = id_cls

        n_aggr, applied_offset = 0, False
        for a in self.world.get_actors(ids):
            cls = id_cls[a.id]
            limit = a.get_speed_limit()
            limit = limit if limit and limit > 10.0 else 30.0
            pct = target_pct(cls, limit, cfg['speed'], rng)
            aggressive = cls in ('car', 'motorcycle') and rng.random() < cfg['aggressive']
            if aggressive:
                n_aggr += 1
                tm.vehicle_percentage_speed_difference(a, pct - 20.0)        # 20 points faster
                _try(tm.distance_to_leading_vehicle, a, 0.5)                 # short gap
                _try(tm.auto_lane_change, a, True)                           # lane changes on
                _try(tm.ignore_lights_percentage, a, 20.0)                   # relaxed stop margin
            else:
                tm.vehicle_percentage_speed_difference(a, pct)
            if has_offset and cfg.get('lane_offset_m', 0.0) > 0 and cls in ('motorcycle', 'slow'):
                applied_offset |= _try(tm.vehicle_lane_offset, a, rng.uniform(-1, 1) * cfg['lane_offset_m'])

        # pedestrians (original helper; 'crossing' = CARLA pedestrian cross factor)
        random.seed(cfg.get('traffic_seed', 0))
        walker_bps = list(self.world.get_blueprint_library().filter('walker.pedestrian.*'))
        self.walkers_ids = env_utils.spawn_pedestrians(amount=cfg['pedestrians'], blueprints=walker_bps,
                                                       client=self.client, running=0.0, crossing=cfg['jay'])

        got = {k: 0 for k in counts}
        for c in id_cls.values():
            got[c] += 1
        self.traffic_summary = dict(req_vehicles=cfg['vehicles'], got_vehicles=len(ids),
                                    req_peds=cfg['pedestrians'], got_peds=len(self.walkers_ids) // 2,
                                    by_class=got, aggressive=n_aggr, lane_offset_applied=applied_offset)
        print('[BD] traffic summary:', self.traffic_summary)


class EpisodeMonitor:
    """Adds TTC / freezing / distance / collision-partner logging around the ORIGINAL agent.evaluate()."""

    def __init__(self, env, ttc_thr=1.5, freeze_kmh=1.0, ahead=40.0, half_width=2.0,
                 clear_dist=15.0, margin=3.0, warmup=30, max_resets=4):
        self.env, self.ttc_thr, self.freeze_kmh = env, ttc_thr, freeze_kmh
        self.ahead, self.half_width, self.clear_dist = ahead, half_width, clear_dist
        self.margin, self.warmup, self.max_resets = margin, warmup, max_resets
        self.resets = 0
        self.errors = 0
        self._clear()
        env.register_event(CARLAEvent.ON_COLLISION, self._on_collision)
        env.register_event(CARLAEvent.RESET, self._on_reset)
        self._orig_step = env.step
        env.step = self._step

    def _clear(self):
        self.steps = self.ttc_low = self.freeze = self.nonred = 0
        self.dist = 0.0
        self.coll_actor = ''

    def begin(self):
        self.resets = 0
        self.errors = 0
        self._clear()

    def _on_reset(self, **kw):
        self.resets += 1
        if self.resets > self.max_resets:
            raise RuntimeError('episode kept ending before step 32; aborting this seed')
        self._clear()

    def _on_collision(self, actor=None, **kw):
        self.coll_actor = str(actor)

    def _step(self, actions):
        out = self._orig_step(actions)
        try:
            self._measure()
        except Exception:
            self.errors += 1
        return out

    def _measure(self):
        env = self.env
        ego = env.vehicle
        t = ego.get_transform()
        loc, f, r = t.location, t.get_forward_vector(), t.get_right_vector()
        vel = ego.get_velocity()
        v_kmh = 3.6 * math.sqrt(vel.x ** 2 + vel.y ** 2 + vel.z ** 2)
        ego_long = vel.x * f.x + vel.y * f.y
        self.steps += 1
        self.dist += (v_kmh / 3.6) * env.tick_time

        actors = env.world.get_actors()
        nearest = None
        for a in itertools.chain(actors.filter('vehicle.*'), actors.filter('walker.pedestrian.*')):
            if a.id == ego.id:
                continue
            l = a.get_location()
            dx, dy = l.x - loc.x, l.y - loc.y
            lon, lat = dx * f.x + dy * f.y, dx * r.x + dy * r.y
            if 0.0 < lon < self.ahead and abs(lat) < self.half_width and (nearest is None or lon < nearest[0]):
                nearest = (lon, a)

        ttc = float('inf')
        if nearest is not None:
            av = nearest[1].get_velocity()
            closing = ego_long - (av.x * f.x + av.y * f.y)
            if closing > 0.1:
                ttc = max(nearest[0] - self.margin, 0.1) / closing
        if ttc < self.ttc_thr:
            self.ttc_low += 1

        if self.steps > self.warmup:
            red = False
            if ego.is_at_traffic_light():
                red = ego.get_traffic_light_state() in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow)
            if not red:
                self.nonred += 1
                if v_kmh < self.freeze_kmh and (nearest is None or nearest[0] > self.clear_dist):
                    self.freeze += 1

    def result(self):
        return dict(dist_m=round(self.dist, 2),
                    low_ttc_pct=round(100.0 * self.ttc_low / max(self.steps, 1), 2),
                    freeze_pct=round(100.0 * self.freeze / max(self.nonred, 1), 2),
                    collision_actor=self.coll_actor, retries=max(self.resets - 1, 0),
                    monitor_errors=self.errors)
