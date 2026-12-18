"""Paired virtual TEM experiments with recorded pole observations or new renders."""
import argparse
import copy
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = Path(__file__).resolve().parent
K = HERE.parent
RECORDS = HERE / 'records'
OUT = K / 'response-output'
OUT.mkdir(exist_ok=True, parents=True)
sys.path[:0] = [str(K / p) for p in ['agent', 'src', 'extension']]
import tem
from tem import G, tw, SC, PPD

TRIALS = {
    'original': (8171228, 99062, 12, ['minrisk']),
    'locked': (9282173, 312816, 8, ['minrisk', 'stop', 'review']),
    'guard': (9282173, 312816, 8, ['guard']),
    'confirm': (6158071, 421190, 8, ['minrisk', 'stop', 'review', 'guard']),
}


def load(name):
    return json.loads((RECORDS / (name + '.json')).read_bytes())


def setup(pool, render):
    cal = json.loads((K/'inputs/main_metrics_bc20b30.json').read_bytes())['calibration_full']
    G.update(A=np.array(cal['A_affine_px_per_deg']), t0=np.array(cal['t0_affine']))
    tem.USE_BANK = True
    if not render:
        return
    ref = json.loads((K/'reference/v2.json').read_bytes())
    selected = [v for k,v in ref['limits'].items() if k.startswith('LRO') and k.endswith('pole')]
    G.update(limit=float(np.median([v['limit'] for v in selected])),
             gap={h:float(np.median([v[f'gap_{h}'] for v in selected])) for h in (False,True)})
    T = sorted({tuple(r['label']) for r in ref['rows']})
    fr,b = zip(*pool.map(tw.train_frame, enumerate(T)))
    model = tw.Model(list(fr), temp=False, bands=list(b), fit_sign=True)
    dif = np.array([x['fixed']-d for x,d in zip(b,model.D) if x['ok']])
    model.self_dis_fault = lambda fault: float(np.median(np.hypot(*(dif-fault).T))/PPD)
    G['model'] = model


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(name, pool, render):
    from plans import plan
    from guard import guard
    seed, noise, n, arms = TRIALS[name]
    rng = np.random.default_rng(seed)
    starts = np.stack([rng.uniform(-8,1.5,n),rng.uniform(1.8,3.4,n)],1)
    pairs = [(sc,k) for sc in SC for k in range(n)]
    rng.shuffle(pairs)
    tapes = load(name)
    reviews = load(name+'-reviews') if 'review' in arms else {}
    episodes = [tem.Episode(str(i),sc,k,starts[k],noise+k,arm)
                for i,(sc,k) in enumerate(pairs) for arm in arms]
    for t in range(1,9):
        active = [e for e in episodes if not e.end]
        if not active:
            break
        def key(e):
            return e.sim.t.tobytes(), str(e.sim.rng.bit_generator.state)
        if render:
            jobs = {key(e): copy.deepcopy(e.sim) for e in active}
            images = dict(zip(jobs, pool.map(tem.sensor, jobs.values())))
        decisions = {}
        requested = {}
        for e in active:
            tape = tapes[e.key][e.arm][-1][t-1]
            if render:
                reading = images[key(e)]
                require(reading[1] == tape[1] and
                        ((reading[0] is None and tape[0] is None) or
                         (reading[0] is not None and tape[0] is not None and
                          np.allclose(reading[0], tape[0], atol=1.e-6, rtol=1.e-6))),
                        f'{name} {e.key} {e.arm} frame {t}: render differs')
            else:
                # Only forward the pole reading and sensor status for this frame.
                reading = (None if tape[0] is None else np.array(tape[0]),
                           tape[1], tape[2])
            e.observe(reading)
            if e.end or 'options' not in e.row or e.arm=='minrisk' or not e.hist:
                continue
            policy = guard if e.arm=='guard' else plan
            u, view = policy(e.arm, e.q.copy(), e.hist, e.proposals)
            e.proposals['P'] = u
            e.row['options']['P'] = tem.vec(u)
            e.row['plan'] = view
            decisions[e] = 'P'
            if e.arm=='review' and view['ask']:
                requested[e.key] = view
        group = reviews.get(str(t), {})
        require(requested == {key:rec['view'] for key,rec in group.items()},
                f'{name} frame {t}: review states differ')
        for e in active:
            if e.end:
                continue
            choice = decisions.get(e)
            by_agent = e.arm=='review' and e.key in group
            if by_agent:
                choice = group[e.key]['choice']
                require(choice in requested[e.key]['allow'], 'invalid bounded response')
            e.move(choice)
            if choice:
                e.row['llm'] = by_agent
            tape = tapes[e.key][e.arm][-1][t-1]
            if len(tape) == 5:
                require(e.row['decision']==tape[3] and
                        np.allclose(e.row['action'], tape[4], atol=1.e-6),
                        f'{name} {e.arm} {e.key}: command mismatch on frame {t}')
            else:
                require('action' not in e.row, 'unexpected action')
    rows = [e.score() for e in episodes]
    for r in rows:
        k, sc, seed, start, end, final, steps = tapes[r['id']][r['arm']]
        require([k,sc,seed,start,end,len(steps)] ==
                [r[x] for x in ['k','scenario','seed','start','end','images']] and
                np.isclose(final,r['final'],atol=1.e-6), 'trajectory differs')
    (OUT/(name+'.json')).write_text(json.dumps(rows, default=lambda v:v.item()))
    print(name, {a:sum(r['images'] for r in rows if r['arm']==a) for a in arms})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render', action='store_true', help='render and estimate poles again')
    parser.add_argument('--workers', type=int, default=3)
    opt = parser.parse_args()
    with ThreadPoolExecutor(max_workers=opt.workers) as pool:
        setup(pool, opt.render)
        for name in TRIALS:
            run(name,pool,opt.render)


if __name__=='__main__':
    sys.modules['runner'] = sys.modules[__name__]
    main()
