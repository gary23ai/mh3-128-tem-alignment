"""Small-sample online identification of coupled and delayed motion. No hardware interface."""
import sys,json
from pathlib import Path
import numpy as np
from multiprocessing import Pool
from active_twin import Controller,tw,G,PPD,C0,TOL_READ,TOL_TRUE,MAX_IMG,MAX_STEP
SC=('nominal','slower','reverse','rotate','memory','mixed')
arms=('fixed','adaptive','matrix')
class Matrix:
    """Bayesian linear response estimate in calibrated tilt coordinates.

    Response is I+B for the two current axes, with one shared lag fraction
    multiplying (previous command - current command). Fit with independent
    ridge priors. A weakly excited controller starts close to fixed gain.
    """
    def __init__(self,A):
        self.A=A;self.q=None;self.u=np.zeros(2);self.old=np.zeros(2)
        self.prec=np.diag([.12,.32,.32,.12,.20])
        self.score=np.zeros(5)
    def act(self,d):
        q=np.linalg.solve(self.A,d)
        if self.q is not None:
            dx,dy=self.u;lx,ly=self.old-self.u
            X=np.array([[dx,dy,0,0,lx],[0,0,dx,dy,ly]])
            err=q-self.q-self.u
            # Bound the influence of a badly localized pole.
            bound=.12+.8*np.linalg.norm(self.u)+.45*np.linalg.norm(self.old)
            err*=min(1.,bound/max(1e-12,np.linalg.norm(err)))
            self.prec+=X.T@X
            self.score+=X.T@err
        pars=np.linalg.solve(self.prec,self.score)
        self.lag=float(np.clip(pars[-1],0,.45))
        B=np.eye(2)*(1-self.lag)+pars[:4].reshape(2,2)
        u,s,v=np.linalg.svd(B)
        self.J=u@np.diag(np.clip(s,.55,1.7))@v
        correction=-np.linalg.solve(self.J,q+self.lag*self.u)
        delta=correction*min(1.,MAX_STEP/np.linalg.norm(correction))
        self.old=self.u;self.u=delta;self.q=q
        return delta
def run(item):
    sc,k,start,arm=item
    sim=tw.Twin(G['A'],G['t0'],PPD,haadf_in=False,A_true_scale=(1.,1.),seed=88100+k)
    sim.t=np.array(start,float)
    agent=Matrix(G['A']) if arm=='matrix' else Controller(G['A'],arm!='fixed')
    history=[];miss=0;end='out of images';previous=np.zeros(2)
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
        row.update(action=delta.tolist())
        if arm=='matrix':row.update(jacobian=agent.J.tolist(),lag=agent.lag)
        else:row.update(gain=agent.gain.tolist())
        # Only the virtual mechanism sees the injected motion model.
        moved=delta
        if sc=='slower':moved=delta*np.array([.62,.87])
        if sc=='reverse':
            dead=np.where(delta*previous<0,.10,0.)
            moved=np.sign(delta)*np.maximum(0,np.abs(delta)-dead)
        if sc in ('rotate','mixed'):
            angle=np.deg2rad(-12. if sc=='rotate' else 7.)
            moved=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])@delta
        if sc=='memory':moved=.7*delta+.3*previous
        if sc=='mixed':moved=.8*(moved*np.array([.8,1.1]))+.2*previous
        sim.move(moved);previous=delta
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
    rr=np.random.default_rng(88167)
    starts=np.stack([rr.uniform(-8,1.5,40),rr.uniform(1.8,3.4,40)],1)
    jobs=[(sc,k,start,learn) for k,start in enumerate(starts) for sc in SC for learn in arms]
    with Pool(6) as p,(dest/'episodes.jsonl').open('w') as f:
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
