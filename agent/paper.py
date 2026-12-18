import json
from pathlib import Path
data=json.loads((Path(__file__).parent/'records/runs/tem-test/results.json').read_bytes())
base={r['id']:r['images'] for r in data if r['arm']=='matrix'}
print('policy,frames,mean,fewer,more')
for arm,ref in [('fixed',[320,10,31]),('matrix',[284,0,0]),('bank',[266,22,5]),('minrisk',[255,27,1]),('joint',[265,19,2])]:
 rows=[x for x in data if x['arm']==arm]
 assert len(rows)==72 and all(x['end']=='aligned' and x['final']<=.15 and len(x['trace'])==x['images']<=8 for x in rows)
 dif=[x['images']-base[x['id']] for x in rows]
 n=sum(x['images'] for x in rows)
 vals=[n,sum(v<0 for v in dif),sum(v>0 for v in dif)]
 assert vals==ref
 print(arm,n,round(n/72,2),*vals[1:],sep=',')
actions=[t for x in rows for t in x['trace'] if t.get('llm')]
assert (len(actions),sum(t['decision']!='M' for t in actions))==(110,39)

