"""Recount all paired episodes and decision interventions. Python standard library only."""
import json
from math import hypot
from pathlib import Path

D = Path(__file__).resolve().parent / 'records'


def load(name):
    return json.loads((D / (name + '.json')).read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def main():
    summary = load('summary')
    original = load('original')
    source = D.parents[1] / 'agent/records/runs/tem-test/results.json'
    old = {(r['k'], r['scenario']): r for r in json.loads(source.read_bytes())
           if r['arm']=='minrisk'}
    require(len(original)==len(old)==72, 'wrong number of reference trials')
    total = 0
    for row in original.values():
        k, sc, seed, start, end, _, tape = row['minrisk']
        ref = old[k, sc]
        require([seed,start,end,len(tape)]==[ref[f] for f in ('seed','start','end','images')],
                'original replay differs')
        total += len(tape)
    require(total==255, 'reference image count')
    print('Reference replay:',len(old),'trajectories,',total,'frames')
    arms = ['minrisk','stop','review','guard']
    overall = {a:0 for a in arms}
    all_reviews = all_changes = 0
    group_frames = {key:dict.fromkeys(arms,0) for key in
                    ('nominal','slower','reverse','rotate','memory','mixed')}
    for batch in ['locked','confirm']:
        rows = load(batch)
        if batch=='locked':
            for key, row in load('guard').items():
                rows[key].update(row)
        reviews = load(batch+'-reviews')
        used = set()
        require(len(rows)==48, 'incomplete panel')
        pairs = set()
        scores = {a:[0,0,0] for a in arms}
        for key, by_arm in rows.items():
            require(set(by_arm)==set(arms), 'arm missing')
            base = by_arm['minrisk']
            pairs.add((base[0],base[1]))
            for arm, obs in by_arm.items():
                _, _, _, _, end, final, tape = obs
                require(obs[:4]==base[:4], 'initial condition or seed differs')
                require(1<=len(tape)<=8, 'invalid frame budget')
                require(tape[0][:3]==base[-1][0][:3], 'initial observations differ')
                require(end=='aligned' and final<=0.15 and len(tape[-1])==3, 'invalid terminal')
                for frame, rec in enumerate(tape[:-1],1):
                    if len(rec)==3:
                        require(rec[0] is None, 'missing command')
                        continue
                    choice, command = rec[3:5]
                    require(hypot(*command)<=3.0000001, 'command out of bounds')
                    if arm!='review' or frame==1:
                        continue
                    entry = reviews.get(str(frame),{}).get(key)
                    if entry is None:
                        require(choice=='P', 'unrecorded intervention')
                        continue
                    view = entry['view']
                    require(view['ask'] and view['posterior_max']<=0.925 and frame<=4,
                            'unexpected review')
                    require(choice==entry['choice'] and choice in view['allow'], 'invalid choice')
                    used.add((str(frame),key))
                    all_changes += int(choice!='P')
                overall[arm] += len(tape)
                group_frames[obs[1]][arm] += len(tape)
                delta = len(tape)-len(base[-1])
                scores[arm][0 if delta<0 else 2 if delta>0 else 1] += 1
        require(len(pairs)==48, 'duplicate trial keys')
        require(used=={(f,k) for f,choices in reviews.items() for k in choices}, 'review keys')
        all_reviews += len(used)
        counts = {}
        for arm in arms:
            counts[arm] = sum(len(x[arm][-1]) for x in rows.values())
            metric = summary[batch][arm]
            require(counts[arm]==metric['images'] and metric['success']==48 and
                    metric['false_stops']==0 and scores[arm]==metric['win_tie_loss'],
                    'wrong paired summary')
        print(batch, counts, 'reviews',len(used))
    require(list(overall.values())==[355,335,333,339], 'wrong image totals')
    require((all_reviews, all_changes)==(32,1), 'wrong number of decisions')
    print('96 matched trials per policy:',overall)
    print(all_reviews,'bounded reviews,',all_changes,'changed command')
    print('Response group /',*arms)
    for group,counts in group_frames.items():
        print(group,*counts.values())
    for name in ['stress','transfer']:
        for arm, record in load(name).items():
            require(len(record['rows'])==144 and list(map(sum,zip(*record['rows'])))==record['total'],
                    'wrong proxy summary')
            print('Noisy-pole proxy',name,arm,record['total'])


if __name__=='__main__':
    main()
