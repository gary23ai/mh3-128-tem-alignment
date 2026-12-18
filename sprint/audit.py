"""Post hoc sign warnings for recorded measurements and audit of virtual choices."""
from collections import Counter
from pathlib import Path
from math import isfinite
import json

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'revision/records'


def direction_warning(t0, te, half_width, status, atlas=None, bands=None):
    """Describe one axis in degrees without access to ground truth or instruments."""
    if status not in ('confirmed','single'):
        return 'withhold: reader abstained'
    if not all(isfinite(v) for v in (t0,te,half_width)) or half_width<0:
        return 'withhold: invalid estimate'
    delta = t0-te
    if abs(delta)<=half_width:
        return 'withhold: interval touches zero'
    if any(not isfinite(v) or (t0-v)*delta<=0 for v in (atlas,bands) if v is not None):
        return 'withhold: channels disagree'
    return 'positive' if delta>0 else 'negative'


def recorded():
    rows = json.loads((ROOT/'reference/v2.json').read_bytes())['rows']
    rows = [x for x in rows if x['proto']=='LRO' and x['side']=='inv_outlier']
    assert len(rows)==17 and len({tuple(x['label']) for x in rows})==14
    axes = {}
    for j,name in enumerate(['alpha','beta']):
        counts = Counter()
        for x in rows:
            t0, te, h = (x[k][j] for k in ('t0','te','h'))
            reported = x['status']!='abstain'
            interval = direction_warning(t0,te,h,x['status'])
            agreement = direction_warning(t0,te,h,x['status'],x['ta'][j],x['tm'][j])
            # Labels enter only after the two decisions are fixed.
            truth = t0-x['label'][j]
            counts['images'] += 1
            counts['inside_empirical_interval'] += int(abs(x['label'][j]-te)<=h)
            for policy,keep in [('reader',reported),('width',not interval.startswith('withhold')),
                                ('width_and_channel_sign',not agreement.startswith('withhold'))]:
                if keep:
                    counts[policy+'_retained']+=1
                if keep and abs(truth)>.25:
                    counts[policy+'_scored']+=1
                    counts[policy+'_wrong']+=int(truth*(t0-te)<=0)
        axes[name] = dict(images=counts['images'],inside_empirical_interval=counts['inside_empirical_interval'])
        for policy in ('reader','width','width_and_channel_sign'):
            n = counts[policy+'_scored']
            axes[name][policy] = dict(retained=counts[policy+'_retained'],scored=n,
                                      wrong=counts[policy+'_wrong'] if n else None)
    assert axes['alpha']['width']==dict(retained=9,scored=9,wrong=1)
    assert axes['beta']['width']==dict(retained=0,scored=0,wrong=None)
    return axes


def lower_mean(allow, scores):
    """Post hoc two-choice replay rule. Return None on ties or invalid scores."""
    labels = list(allow)
    if len(labels)!=2 or len(set(labels))!=2:
        raise ValueError('Expected two distinct allowed choices.')
    means = {label:float(scores[label][0]) for label in labels}
    if not all(isfinite(v) for v in means.values()) or len(set(means.values()))<2:
        return None
    return min(means,key=means.get)


def virtual():
    changes = []
    comparisons = {}
    for batch in ('locked','confirm'):
        reviews = json.loads((D/(batch+'-reviews.json')).read_bytes())
        rows = json.loads((D/(batch+'.json')).read_bytes())
        matches = trials = 0
        for frame, by_key in reviews.items():
            for key, review in by_key.items():
                view = review['view']
                allowed = view['allow']
                means = {action:view['scores'][action][0] for action in allowed}
                assert len(set(means.values()))==len(allowed)==2
                choice = review['choice']
                matches += int(choice==lower_mean(allowed,view['scores']))
                trials += 1
                item = rows[key]
                t = int(frame)-1
                assert item['review'][-1][t][3]==choice
                if choice=='P':
                    continue
                prev = item['stop'][-1]
                current = item['review'][-1]
                assert prev[:t]==current[:t] and prev[t][:3]==current[t][:3]
                assert prev[t][3]=='P'
                changes.append(dict(batch=batch,trial=key,frame=int(frame),response=item['review'][1],
                                    selected=choice,posterior_max=view['posterior_max'],
                                    mean_risk=means, q80={a:view['scores'][a][1] for a in allowed},
                                    frames={arm:len(item[arm][-1]) for arm in ('minrisk','stop','review')}))
        comparisons[batch]=dict(choices=trials,lower_mean_matches=matches)
        assert matches==trials==16
    assert len(changes)==1
    return dict(comparisons=comparisons,changed=changes)


if __name__=='__main__':
    assert lower_mean(['P','B'],{'P':[.172],'B':[.166]})=='B'
    assert lower_mean(['P','B'],{'P':[.1],'B':[.1]}) is None
    assert direction_warning(0,1,1,'single').startswith('withhold')
    assert direction_warning(0,1,.5,'single',1,-1).startswith('withhold')
    print(json.dumps(dict(recorded=recorded(),virtual=virtual()),indent=2))

