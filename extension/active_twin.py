"""Online estimation of actuator response in a simulation only. No hardware interface.
Use the independent atlas and line-crossing twin of twin_loop, with its original
thresholds and stopping conditions. Controller receives pole readings only.
"""
import json,sys
from pathlib import Path
import numpy as np
from multiprocessing import Pool
import twin_loop as tw
from twin_loop import G,PPD,C0,TOL_READ,TOL_TRUE,MAX_IMG,MAX_STEP
SC={**tw.SC,'beta high':dict(haadf=False,scale=(1,1.4)),
    'unequal axes':dict(haadf=False,scale=(.65,1.3)),
    'alpha low':dict(haadf=False,scale=(.55,1))}
class Controller:
    def __init__(self,A,learn=True):
        self.A=A
        self.learn=learn
        self.prev=None
        self.last=None
        # Ridge shrinkage to unit response, equivalent to one 0.2 degree prior move.
        self.xx=np.full(2,.04)
        self.xy=np.full(2,.04)
        self.gain=np.ones(2)
    def act(self,d):
        q=np.linalg.solve(self.A,d)
        if self.prev is not None and self.learn:
            u=self.last
            dy=q-self.prev
            # Limit the impact of a single detection jump in tilt coordinates.
            innov=(dy-u*self.gain).clip(-.7*np.abs(u)-.08,.7*np.abs(u)+.08)
            self.xy+=u*(u*self.gain+innov)
            self.xx+=u**2
            self.gain=(self.xy/self.xx).clip(.45,1.6)
        delta=-q/self.gain
        self.prev=q
        self.last=delta*min(1,MAX_STEP/np.linalg.norm(delta))
        return self.last
def run(job):
    sc,k,start,learn=job
    cfg=SC[sc]
    sim=tw.Twin(G['A'],G['t0'],PPD,haadf_in=cfg['haadf'],A_true_scale=cfg['scale'],seed=1000+k)
    sim.t=np.array(start,float)
    angle=np.random.default_rng(k).uniform(0,2*np.pi)
    fault=cfg.get('fault',0)*PPD*np.array([np.cos(angle),np.sin(angle)])
    agent=Controller(G['A'],learn)
    log=[];miss=0;end='out of images'
    for n in range(1,MAX_IMG+1):
        d,source=tw.read('merged',sim.render(center=C0-256),fault)
        row=dict(frame=n,source=source)
        log.append(row)
        if d is None:
            miss+=1
            if miss==2:end='handed over';break
            continue
        miss=0
        row['pole']=d.tolist()
        if np.linalg.norm(d)/PPD<TOL_READ:
            end='aligned' if sim.misorientation()<=TOL_TRUE else 'false stop'
            break
        delta=agent.act(d)
        row.update(gain=agent.gain.tolist(),action=delta.tolist())
        sim.move(delta)
    return dict(scenario=sc,k=k,adaptive=learn,end=end,images=n,final=float(sim.misorientation()),trace=log)
def main():
    base=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True)
    cal=json.loads((Path(tw.__file__).resolve().parents[1]/'inputs/main_metrics_bc20b30.json').read_bytes())['calibration_full']
    ref=json.loads((base/'v2.json').read_bytes())
    L=[v for k,v in ref['limits'].items() if k.startswith('LRO') and k.endswith('pole')]
    G.update(A=np.array(cal['A_affine_px_per_deg']),t0=np.array(cal['t0_affine']),
        limit=float(np.median([v['limit'] for v in L])),
        gap={h:float(np.median([v[f'gap_{h}'] for v in L])) for h in [False,True]})
    T=sorted({tuple(r['label']) for r in ref['rows']})
    X=[tw.train_frame(item) for item in enumerate(T)]
    fr,b=zip(*X)
    M=tw.Model(list(fr),temp=False,bands=list(b),fit_sign=True)
    dif=np.array([x['fixed']-d for x,d in zip(b,M.D) if x['ok']])
    M.self_dis_fault=lambda fault:float(np.median(np.hypot(*(dif-fault).T))/PPD)
    G['model']=M
    rr=np.random.default_rng(42)
    starts=np.stack([rr.uniform(-8,1.5,40),rr.uniform(1.8,3.4,40)],1)
    jobs=[(sc,k,start,learn) for k,start in enumerate(starts) for sc in SC for learn in [False,True]]
    with Pool(4) as p,(dest/'episodes.jsonl').open('w') as f:
        for i,row in enumerate(p.imap_unordered(run,jobs)):
            print(json.dumps(row),file=f,flush=True)
            if (i+1)%14==0:print(i+1,'/',len(jobs),flush=True)
    rows=[json.loads(line) for line in (dest/'episodes.jsonl').read_text().splitlines()]
    report={}
    for sc in SC:
        report[sc]={}
        for learn in (False,True):
            take=[r for r in rows if r['scenario']==sc and r['adaptive']==learn]
            report[sc][str(learn)]=dict(n=len(take),images=sum(r['images'] for r in take),
                aligned=sum(r['end']=='aligned' for r in take),
                wrong=sum(r['end']=='false stop' for r in take),
                handoff=sum(r['end']=='handed over' for r in take))
        print(sc,report[sc],flush=True)
    (dest/'metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
