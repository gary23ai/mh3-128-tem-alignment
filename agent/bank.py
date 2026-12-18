"""Discrete response prior. Fit to measured displacements only, no fault identifier."""
from itertools import product
import numpy as np
from functools import lru_cache
@lru_cache(None)
def prior():
 blocks=[
 (0.24,[(1,1,0,0,0)]),
 (0.16,[(1,1,a,0,0) for a in range(-20,21,5) if a]),
 (0.16,list(product([.50,.65,.8,.95,1.1],[.55,.7,.85,1.,1.15],[0],[0],[0]))),
 (0.14,[(1,1,0,l,0) for l in [.1,.15,.2,.25,.30,.35,.40]]),
 (0.13,[(1,1,0,0,d) for d in [.05,.09,.13,.17]]),
 (0.17,list(product([.65,.8,.95,1.1],[.7,.85,1.,1.15],[-15,-10,-5,0,5,10,15],[.1,.2,.3],[0])))]
 params=np.array([p for _,items in blocks for p in items])
 w=np.array([mass/len(items) for mass,items in blocks for _ in items])
 x,y,t,l,b=params.T;t=np.deg2rad(t)
 A=np.stack([np.stack([x*np.cos(t),-x*np.sin(t)],1),np.stack([y*np.sin(t),y*np.cos(t)],1)],1)*(1-l[:,None,None])
 return A,l[:,None],b[:,None],np.log(w)
def ensemble(q,hist,options,limited):
 A,l,b,log=prior()
 def shift(u,p):
  v=np.sign(u)*np.maximum(0,np.abs(u)-b*(u*p<0))
  return np.einsum('nij,nj->ni',A,v)+l*p
 for j,h in enumerate(hist):
  new=hist[j+1]['q'] if j+1<len(hist) else q
  v=shift(h['u'],h['prev'])
  scale=.033+.05*np.abs(v)
  log=log-np.sum(.5*((new-h['q']-v)/scale)**2+np.log(scale),axis=1)
 w=np.exp(log-log.max());w/=w.sum()
 p=hist[-1]['u']
 J=np.einsum('n,nij->ij',w,A)
 u=-np.linalg.solve(J,q+w@(l*p))
 u+=np.sign(u)*(u*p<0)*float(w@b[:,0])
 options['B']=limited(u)
 def risk(a):
  rem=np.linalg.norm(q+shift(a,p),axis=1)
  return float(w@rem)
 risks={k:round(risk(a),3) for k,a in options.items()}
 return risks

