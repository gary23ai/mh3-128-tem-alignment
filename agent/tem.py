"""Virtual stage only. Matched response models, image rendering and fixed stopping rule."""
import sys, json, math, copy, hashlib
from pathlib import Path
import numpy as np
from matrix import Matrix,Controller,tw,G,PPD,C0,TOL_READ,TOL_TRUE,MAX_IMG,MAX_STEP,SC
def setup():
 base=Path('/task/results')
 cal=json.loads(Path('/task/inputs/main_metrics_bc20b30.json').read_bytes())['calibration_full']
 ref=json.loads((base/'v2.json').read_bytes())
 L=[v for k,v in ref['limits'].items() if k.startswith('LRO') and k.endswith('pole')]
 G.update(A=np.array(cal['A_affine_px_per_deg']),t0=np.array(cal['t0_affine']),limit=float(np.median([v['limit'] for v in L])),gap={h:float(np.median([v[f'gap_{h}'] for v in L])) for h in (False,True)})
 T=sorted({tuple(r['label']) for r in ref['rows']})
 from multiprocessing import get_context
 with get_context('fork').Pool(5) as p:pairs=p.map(tw.train_frame,enumerate(T))
 fr,b=zip(*pairs)
 model=tw.Model(list(fr),temp=False,bands=list(b),fit_sign=True)
 dif=np.array([x['fixed']-d for x,d in zip(b,model.D) if x['ok']])
 model.self_dis_fault=lambda fault:float(np.median(np.hypot(*(dif-fault).T))/PPD)
 G['model']=model

def motion(sc,u,prev):
 moved=u
 if sc=='slower':moved=u*np.array([.62,.87])
 if sc=='reverse':moved=np.sign(u)*np.maximum(0,np.abs(u)-np.where(u*prev<0,.10,0.))
 if sc in ('rotate','mixed'):
  a=np.deg2rad(-12. if sc=='rotate' else 7.)
  moved=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@u
 if sc=='memory':moved=.7*u+.3*prev
 if sc=='mixed':moved=.8*(moved*np.array([.8,1.1]))+.2*prev
 return moved
def limited(x):return x*min(1.,MAX_STEP/max(1.e-9,np.linalg.norm(x)))
def vec(x):return np.round(x,3).tolist()
def options(q,agent,hist,matrix):
 """All branches see only q, earlier commands and observed offsets."""
 u=agent.u; fixed=limited(-q)
 proposals={'M':matrix,'F':fixed}
 if hist:
  prev=hist[-1]; du=q-prev['q']; w=prev['u']; p=prev['prev']
  norm=w@w+1.e-9
  gain=np.clip((du@w)/norm,.5,1.25)
  theta=np.clip(np.arctan2(w[0]*du[1]-w[1]*du[0],w@du),-.4,.4)
  c,s=np.cos(theta),np.sin(theta)
  proposals['R']=limited(-np.array([[c,s],[-s,c]])@q/gain)
  l=np.clip(((du-w)@(p-w))/((p-w)@(p-w)+.0001),0,.4)
  proposals['L']=limited(-(q+l*w)/(1-l))
  proposals['D']=limited(-q+np.where(w*q>0,-.095*np.sign(q),0))
  proposals['S']=limited(-q/gain)
  proposals['X']=limited(1.12*matrix)
 else:gain,theta,l=1.,0.,0.
 return proposals,dict(q=vec(q),last=vec(hist[-1]['u']) if hist else [0,0],gain=round(float(gain),2),turn=round(float(np.degrees(theta)),1),lag=round(float(l),2),fitLag=round(float(agent.lag),2))
class Episode:
 def __init__(self,key,sc,k,start,seed,arm):
  self.key=key;self.sc=sc;self.k=k;self.arm=arm;self.seed=seed;self.start=start.tolist()
  self.sim=tw.Twin(G['A'],G['t0'],PPD,haadf_in=False,A_true_scale=(1.,1.),seed=seed)
  self.sim.t=start.copy();self.a=Matrix(G['A']);self.prev=np.zeros(2)
  self.hist=[];self.trace=[];self.end=None;self.miss=0
 def observe(self,reading):
  if self.end:return
  sim=self.sim
  d,source,sim.rng.bit_generator.state=reading
  self.frame=len(self.trace)+1
  self.row=dict(frame=self.frame,source=source)
  self.trace.append(self.row)
  if d is None:
   self.miss+=1
   if self.miss==2:self.end='handed over'
   if self.frame==MAX_IMG and not self.end:self.end='out of images'
   return
  self.miss=0
  if np.linalg.norm(d)/PPD<TOL_READ:
   self.end='aligned' if sim.misorientation()<=TOL_TRUE else 'false stop';return
  self.q=np.linalg.solve(G['A'],d)
  self.proposals,self.view=options(self.q,self.a,self.hist,self.a.act(d))
  if self.hist and USE_BANK:
   from bank import ensemble
   self.view['predicted_error']=ensemble(self.q,self.hist,self.proposals,limited)
   self.view['recent']=[dict(q=vec(h['q']),u=vec(h['u'])) for h in self.hist[-2:]]
  self.row['observed']=self.view
  self.row['options']={k:vec(u) for k,u in self.proposals.items()}
  if self.frame in [2,3,4,5] and self.hist and self.arm in ('codex','claude','joint') and max(np.linalg.norm(u-self.proposals['M']) for u in self.proposals.values())>.045:
   return dict(**self.view,actions=self.row['options'])
  return None
 def move(self,decision):
  if self.end or 'options' not in self.row:return
  key=decision or ('F' if self.arm=='fixed' else 'M')
  if self.arm in ('bank','minrisk') and self.hist and self.frame in [2,3,4,5] and max(np.linalg.norm(u-self.proposals['M']) for u in self.proposals.values())>.045:
   r=self.view['predicted_error']
   key='B' if self.arm=='bank' else min(r,key=r.get)
  if self.arm=='rule' and self.hist:
   v=self.view
   if abs(v['turn'])>8 and np.linalg.norm(self.hist[-1]['u'])>.8:key='R'
   elif v['lag']>.16 and self.frame>2:key='L'
   elif abs(v['gain']-1)<.08 and v['fitLag']<.05:key='F'
  delta=self.proposals[key].copy()
  self.a.u=delta.copy()
  self.hist.append({'q':self.q,'prev':self.prev,'u':delta})
  self.row.update(action=delta.tolist(),decision=key,llm=bool(decision))
  self.sim.move(motion(self.sc,delta,self.prev));self.prev=delta
  if self.frame==MAX_IMG:self.end='out of images'
 def score(self):
  return dict(k=self.k,scenario=self.sc,seed=self.seed,start=self.start,arm=self.arm,id=self.key,end=self.end,images=len(self.trace),final=float(self.sim.misorientation()),trace=self.trace)
def sensor(sim):
 d,source=tw.read('merged',sim.render(center=C0-256),np.zeros(2))
 return d,source,sim.rng.bit_generator.state
def skey(sim):
 return (sim.t.tobytes(),str(sim.rng.bit_generator.state))
def run(req,exchange):
 global USE_BANK
 USE_BANK=req.get('bank',False)
 setup()
 rr=np.random.default_rng(req['seed']);n=req['n']
 starts=np.stack([rr.uniform(-8,1.5,n),rr.uniform(1.8,3.4,n)],1)
 pairs=[(sc,k) for sc in SC for k in range(n)]
 rr.shuffle(pairs)
 episodes=[Episode(str(i),sc,k,starts[k],req['noise']+k,arm) for i,(sc,k) in enumerate(pairs) for arm in req['arms']]
 # Decisions are batched across independent, randomized episode IDs. No scenario or truth in request.
 from multiprocessing import get_context
 pool=get_context('fork').Pool(8)
 for t in range(1,MAX_IMG+1):
  todo={skey(e.sim):e.sim for e in episodes if not e.end}
  if not todo:break
  data=dict(zip(todo,pool.map(sensor,todo.values(),chunksize=1)))
  batch={}
  for e in episodes:
   if e.end:continue
   v=e.observe(data[skey(e.sim)])
   if v:batch.setdefault(e.arm,{})[e.key]=v
  response=exchange(t,batch) if batch else {}
  for e in episodes:
   pick=response[e.arm][e.key] if e.key in batch.get(e.arm,{}) else None
   e.move(pick)
 pool.close();pool.join()
 return [e.score() for e in episodes]

