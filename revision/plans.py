"""Fit an empirical motion prior from development observations, not the simulated plant."""
from runner import K,np,json,tem,OUT
from functools import lru_cache
import bank
def feature(u,p):
 x,y=u;a,b=p
 return np.array([[x,y,0,0,a-x,-np.sign(x)*(x*a<0)],[0,0,x,y,b-y,-np.sign(y)*(y*b<0)]])
@lru_cache(None)
def learn():
 # The recorded development campaigns identify groups sharing an actuator.
 # No actuator identifier is supplied for a test trajectory. Terminal readings are censored.
 groups={};seen=set()
 for row in json.loads((K/'agent/records/runs/tem-v2/results.json').read_bytes()):
  group=groups.setdefault(row['scenario'],[])
  tr=row['trace'];p=np.zeros(2)
  for j,(s,n) in enumerate(zip(tr,tr[1:])):
   if 'action' not in s:continue
   u=np.array(s['action']);q=np.array(s['observed']['q'])
   key=(row['id'],j,s['observed']['q'][0],*u)
   if key not in seen and ('observed' in n or (j==len(tr)-2 and row['end']=='aligned')):
    end='observed' not in n
    delta=(np.zeros(2) if end else np.array(n['observed']['q']))-q
    scale=(.055 if end else .032)+.05*abs(delta)
    group.append((feature(u,p)/scale[:,None],(delta-u)/scale))
    seen.add(key)
   p=u
 assert len(groups)==6
 regs=np.diag(np.array([.24,.17,.17,.24,.2,.07])**-2)
 params=[]
 for group in groups.values():
  f,d=map(np.concatenate,zip(*group));a=np.linalg.solve(f.T@f+regs,f.T@d)
  a[4:]=np.clip(a[4:],0,[.45,.16]);params.append(a)
 return np.array(params)
def make_posterior(q,h):
 theta=learn();n=len(theta)
 A=theta[:,:4].reshape(n,2,2)+np.eye(2)[None,:,:]*(1-theta[:,4,None,None])
 lag=theta[:,4,None];dead=theta[:,5,None]
 def predict(u,p):
  return np.einsum('nij,j->ni',A,u)+lag*p-dead*np.sign(u)*(u*p<0)
 ll=np.zeros(n)
 for i,r in enumerate(h):
  dq=(q if i==len(h)-1 else h[i+1]['q'])-r['q']
  pred=predict(r['u'],r['prev'])
  sc=.042+.059*np.abs(pred)
  ll-=np.sum(2.5*np.log1p(.25*((dq-pred)/sc)**2)+np.log(sc),axis=1)
 w=np.exp(ll-ll.max());w/=w.sum()
 return A,lag,dead,w,predict
def plan(arm,q,h,options):
 p=h[-1]['u'];A,l,d,w,shift=make_posterior(q,h)
 def inv(a,lag,dead):
  u=np.linalg.solve(a,-q-lag*p)
  return tem.limited(np.linalg.solve(a,-q-lag*p+np.sign(u)*(u*p<0)*dead))
 mean=inv(np.einsum('i,ijk->jk',w,A),float(w@l[:,0]),float(w@d[:,0]))
 if arm=='learned':return mean,{}
 base=bank.ensemble(q,h,options,tem.limited);orig=min(base,key=base.get)
 proposals={**options,'E':mean}
 for j in np.argsort(-w)[:3]:proposals['V'+str(j)]=inv(A[j],l[j],d[j])
 def stats(a):
  errors=np.linalg.norm(q+shift(a,p),axis=1)
  mu=w@errors;idx=np.argsort(errors)
  q80=errors[idx[np.searchsorted(w[idx].cumsum(),.80)]]
  # Smooth approximation to the chance of reaching the stop region after a noisy move.
  hit=w@np.exp(-.5*(errors/(.075+.014*np.linalg.norm(a)))**2)
  return np.array([mu,q80,1-hit])
 scores={k:stats(a) for k,a in proposals.items()}
 robust=min(scores,key=lambda k:scores[k]@[.35,.65,0])
 stop=min(scores,key=lambda k:scores[k]@[.40,.12,.19])
 if arm in ('robust','stop'):
  pick=robust if arm=='robust' else stop
  return proposals[pick],{'pick':pick}
 pick=stop
 # Gated language agent can revert to the original rule only on ambiguous moves.
 keys=['P',orig]
 alt=proposals[orig]
 view={'ask':bool(len(h)<=3 and np.linalg.norm(proposals[pick]-alt)>.075 and w.max()<.925),
 'allow':keys,'now':tem.vec(q),'last':tem.vec(p),'posterior_max':round(float(w.max()),3),
 'scores':{k:np.round(scores[act],3).tolist() for k,act in zip(keys,[pick,orig])},
 'broad':{k:round(float(v),3) for k,v in bank.ensemble(q,h,{**options,'P':proposals[pick]},tem.limited).items() if k in keys}}
 return proposals[pick],view
