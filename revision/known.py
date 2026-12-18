"""Controller screening with independent noisy direct observations. NOT a frame render."""
from runner import *
from plans import plan
from guard import guard
def simulator(n=24):
 cal=json.loads((K/'inputs/main_metrics_bc20b30.json').read_bytes())['calibration_full']
 G.update(A=np.array(cal['A_affine_px_per_deg']),t0=np.array(cal['t0_affine']))
 tem.USE_BANK=True
 arms=['minrisk','stop','guard']
 rng=np.random.default_rng(441764)
 starts=np.stack([rng.uniform(-8,1.5,n),rng.uniform(1.8,3.4,n)],1)
 results={}
 for arm in arms:
  rows=[]
  for k,start in enumerate(starts):
   for sc in SC:
    e=tem.Episode('dev',sc,k,start,98334+k,arm)
    rnd=np.random.default_rng(571806+k)
    while not e.end:
     reading=e.sim.true_pole_px()+rnd.normal(0,.016*PPD,2)
     e.observe((reading,'proxy',e.sim.rng.bit_generator.state))
     action=None
     if not e.end and e.hist and arm not in ('minrisk','matrix'):
      u,view=(guard if arm=='guard' else plan)(arm,e.q,e.hist,e.proposals)
      e.proposals['P']=u;action='P'
     e.move(action)
    rows.append([e.frame,int(e.end=='aligned'),int(e.end=='false stop')])
  v=np.array(rows).reshape(n,6,3)
  results[arm]=dict(by_type=v.sum(axis=0).tolist(),total=v.sum(axis=(0,1)).tolist())
  print(arm,results[arm]['total'],flush=True)
 (OUT/'known.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':simulator()
