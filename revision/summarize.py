"""Paired verification. Resample starting positions, retaining the six correlated actuator conditions."""
from pathlib import Path
import numpy as np,json
K=Path(__file__).resolve().parents[1]
D=K/'response-output'
def read(name):return json.loads((D/(name+'.json')).read_bytes())
def indexed(a,arm):
 return {(r['k'],r['scenario']):r for r in a if r['arm']==arm}
def compare(a,arm,ref):
 r=indexed(a,arm);b=indexed(a,ref)
 assert r.keys()==b.keys() and all(r[i]['seed']==b[i]['seed'] and np.allclose(r[i]['start'],b[i]['start']) for i in r)
 g=sorted(set(k for k,_ in r))
 delta=np.array([r[i]['images']-b[i]['images'] for i in sorted(r)]).reshape(len(g),6)
 rng=np.random.default_rng(306319)
 ci=np.percentile(rng.choice(delta.mean(1),size=(20000,len(g))).mean(1),[2.5,97.5])
 decisions=[s['decision'] for row in r.values() for s in row['trace'] if s.get('llm')]
 return dict(n=len(r),images=sum(row['images'] for row in r.values()),
  success=sum(row['end']=='aligned' for row in r.values()),
  false_stops=sum(row['end']=='false stop' for row in r.values()),
  reviews=len(decisions),changed=sum(d!='P' for d in decisions),
  win_tie_loss=[int(f.sum()) for f in (delta<0,delta==0,delta>0)],
  delta_ci_per_episode=ci.round(4).tolist(),delta_by_start=delta.sum(1).tolist())
if __name__=='__main__':
 s={}
 a=indexed(read('original'),'minrisk')
 old=K/'agent/records/runs/tem-test/results.json'
 if old.exists():
  b=indexed(json.loads(old.read_bytes()),'minrisk')
  assert set(a)==set(b) and len(b)==72
  s['replay']={v:sum(a[i][v]==b[i][v] for i in a) for v in ['images','end','start','seed']}
  print(s['replay'])
 for name in ['locked','confirm']:
  assert (D/(name+'.json')).exists(), 'Run runner.py first'
  data=read(name)
  if name=='locked':data+=read('guard')
  s[name]={}
  for arm in ('minrisk','stop','review','guard','review_vs_stop'):
   d=compare(data,arm.split('_')[0],'stop' if arm=='review_vs_stop' else 'minrisk')
   s[name][arm]=d
   print(name,arm,d['images'],d['success'],d['reviews'],d['changed'],d['win_tie_loss'],d['delta_ci_per_episode'])
 expected=json.loads((K/'revision/records/summary.json').read_bytes())
 assert expected==s, 'Paired summaries differ'
 print('All paired comparisons and clustered intervals reproduced.')
