"""Additional transfer check. Match the broad-prior fallback's original decision window."""
from plans import *
from runner import *
def guard(arm,q,h,options):
 u,v=plan('stop',q,h,options)
 A,l,d,w,shift=make_posterior(q,h)
 err=[]
 for j,r in enumerate(h):
  pred=shift(r['u'],r['prev'])
  dq=(q if j==len(h)-1 else h[j+1]['q'])-r['q']
  err.append(np.sum(((dq-pred)/(.042+.035*np.abs(pred)))**2,1))
 # Require at least one fitted actuator compatible with every step.
 plausible=(np.min(np.max(err,axis=0))<=5.99 and w.max()>.65)
 active=len(h)<=4 and max(np.linalg.norm(a-options['M']) for a in options.values())>.045
 if plausible and active:return u,{'route':'empirical'}
 pred=bank.ensemble(q,h,options,tem.limited)
 return options[min(pred,key=pred.get) if active else 'M'],{'route':'fallback'}
