"""Post hoc transfer stress test. Direct noisy pole proxy only. No frame rendering."""
from runner import *
from plans import plan
from guard import guard
def transfer(n=24):
 cal=json.loads((K/'inputs/main_metrics_bc20b30.json').read_bytes())['calibration_full']
 G.update(A=np.array(cal['A_affine_px_per_deg']),t0=np.array(cal['t0_affine']))
 tem.USE_BANK=True
 rng=np.random.default_rng(241764)
 starts=np.stack([rng.uniform(-8,1.5,n),rng.uniform(1.8,3.4,n)],1)
 params=rng.uniform([.65,.80,-13,0,0],[1.14,1.18,13,.3,.09],size=(n,6,5))
 results={}
 standard=tem.motion
 try:
  for arm in ['minrisk','stop','guard']:
   rows=[]
   for k,start in enumerate(starts):
    for j,sc in enumerate(SC):
     a,b,deg,mem,dead=params[k,j]
     theta=np.deg2rad(deg);co,si=np.cos(theta),np.sin(theta)
     matrix=np.diag([a,b])@np.array([[co,-si],[si,co]])
     def plant(_sc,u,prev):
      act=np.sign(u)*np.maximum(np.abs(u)-np.where(u*prev<0,dead,0),0)
      return (1-mem)*(matrix@act)+mem*prev
     tem.motion=plant
     e=tem.Episode('extra',sc,k,start,99134+k,arm)
     rnd=np.random.default_rng(672278+k*6+j)
     while not e.end:
      reading=e.sim.true_pole_px()+rnd.normal(0,.016*PPD,2)
      e.observe((reading,'proxy',e.sim.rng.bit_generator.state))
      action=None
      if not e.end and e.hist and arm!='minrisk':
       u,_=(guard if arm=='guard' else plan)(arm,e.q,e.hist,e.proposals)
       e.proposals['P']=u;action='P'
      e.move(action)
     rows.append([e.frame,int(e.end=='aligned'),int(e.end=='false stop')])
   v=np.array(rows).reshape(n,6,3)
   results[arm]=dict(rows=rows,total=v.sum(axis=(0,1)).tolist())
   print(arm,results[arm]['total'],flush=True)
 finally:tem.motion=standard
 (OUT/'transfer.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':transfer()
