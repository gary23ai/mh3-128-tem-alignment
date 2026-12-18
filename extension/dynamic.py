"""New simulator starts and nonstationary actuator tests. No hardware interface."""
import sys,json
from pathlib import Path
import numpy as np
from multiprocessing import Pool
from active_twin import Controller,tw,G,PPD,C0,TOL_READ,TOL_TRUE,MAX_IMG,MAX_STEP
SC=('nominal','slow','reversal','step change')
arms=('fixed','adaptive','guarded')
stress='--cross' in sys.argv
if stress:SC=('rotated','lagged')
def run(item):
    sc,k,start,arm=item
    sim=tw.Twin(G['A'],G['t0'],PPD,haadf_in=False,A_true_scale=(1.,1.),seed=(73200 if stress else 63100)+k)
    sim.t=np.array(start,float)
    agent=Controller(G['A'],arm!='fixed')
    history=[];miss=0;end='out of images';previous=np.zeros(2);steps=0
    for n in range(1,MAX_IMG+1):
        d,source=tw.read('merged',sim.render(center=C0-256),np.zeros(2))
        row=dict(frame=n,source=source);history.append(row)
        if d is None:
            miss+=1
            if miss==2:end='handed over';break
            continue
        miss=0
        if np.linalg.norm(d)/PPD<TOL_READ:
            end='aligned' if sim.misorientation()<=TOL_TRUE else 'false stop'
            break
        delta=agent.act(d)
        if arm=='guarded':
            # Require at least 0.3 degrees of cumulative RMS excitation and
            # departure beyond the nominal 15 percent response tolerance.
            use=(agent.xx-.04>=.09)&(abs(agent.gain-1.)>=.15)
            delta=-agent.prev/np.where(use,agent.gain,1.)
            delta*=min(1.,MAX_STEP/np.linalg.norm(delta))
            agent.last=delta
        row.update(gain=agent.gain.tolist(),action=delta.tolist())
        # Disturbances affect the simulator only. Controller sees no fault flag.
        if sc=='nominal':moved=delta
        if sc=='slow':moved=delta*np.array([.7,.75])
        if sc=='reversal':
            dead=np.where(delta*previous<0,.12,0.)
            moved=np.sign(delta)*np.maximum(0,np.abs(delta)-dead)
        if sc=='step change':moved=delta*(np.array([1.25,.75]) if steps<2 else np.array([.65,1.15]))
        if sc=='rotated':
            angle=np.deg2rad(10.)
            moved=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])@delta
        if sc=='lagged':moved=.70*delta+.30*previous
        sim.move(moved)
        previous=delta;steps+=1
    return dict(scenario=sc,k=k,adaptive=arm,end=end,images=n,final=float(sim.misorientation()),trace=history)
def main():
    base=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True,parents=True)
    cal=json.loads((Path(tw.__file__).resolve().parents[1]/'inputs/main_metrics_bc20b30.json').read_bytes())['calibration_full']
    ref=json.loads((base/'v2.json').read_bytes())
    L=[v for k,v in ref['limits'].items() if k.startswith('LRO') and k.endswith('pole')]
    G.update(A=np.array(cal['A_affine_px_per_deg']),t0=np.array(cal['t0_affine']),
        limit=float(np.median([v['limit'] for v in L])),
        gap={h:float(np.median([v[f'gap_{h}'] for v in L])) for h in (False,True)})
    T=sorted({tuple(r['label']) for r in ref['rows']})
    X=[tw.train_frame(item) for item in enumerate(T)]
    fr,b=zip(*X)
    M=tw.Model(list(fr),temp=False,bands=list(b),fit_sign=True)
    dif=np.array([x['fixed']-d for x,d in zip(b,M.D) if x['ok']])
    M.self_dis_fault=lambda fault:float(np.median(np.hypot(*(dif-fault).T))/PPD)
    G['model']=M
    rr=np.random.default_rng(73299 if stress else 63199)
    starts=np.stack([rr.uniform(-8,1.5,40),rr.uniform(1.8,3.4,40)],1)
    jobs=[(sc,k,start,learn) for k,start in enumerate(starts) for sc in SC for learn in arms]
    with Pool(4) as p,(dest/'episodes.jsonl').open('w') as f:
        for i,row in enumerate(p.imap_unordered(run,jobs)):
            print(json.dumps(row),file=f,flush=True)
            if (i+1)%12==0:print(i+1,'/',len(jobs),flush=True)
    rows=[json.loads(line) for line in (dest/'episodes.jsonl').read_text().splitlines()]
    report={}
    for sc in SC:
        report[sc]={}
        for learn in arms:
            take=[r for r in rows if r['scenario']==sc and r['adaptive']==learn]
            report[sc][str(learn)]=dict(n=len(take),images=sum(r['images'] for r in take),
                aligned=sum(r['end']=='aligned' for r in take),
                wrong=sum(r['end']=='false stop' for r in take),
                handoff=sum(r['end']=='handed over' for r in take))
        print(sc,report[sc],flush=True)
    (dest/'metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
