"""Recalculate paper endpoints. Run with no arguments for the compact evidence or pass results."""
from pathlib import Path
from statistics import mean,median
from collections import defaultdict,Counter
import json,csv,sys,math
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def get(p):return json.loads(p.read_bytes())
def t128(o):
 a=get(o/'v2.json')
 r=[x for x in a['rows'] if x['proto']=='LRO' and x['side']=='inv_outlier']
 assert len(r)==17 and len({tuple(x['label']) for x in r})==14
 for f in ('mean','ta','tm','te'):
  for i in (0,1):
   e=[abs(x[f][i]-x['label'][i]) for x in r];axis=[x for x in r if abs(x['t0'][i]-x['label'][i])>.25]
   wrong=sum((x[f][i]-x['t0'][i])*(x['label'][i]-x['t0'][i])<=0 for x in axis)
   print(f,'ab'[i],'MAE',round(mean(e),4),'wrong',wrong,'/',len(axis))
 print(Counter(x['status'] for x in r),'additional false accepts',a['table']['wrong more']['accepted'])
 extra={x['name']:x for x in get(o/'extra.json')['unknown']};poles=[];bands=[]
 for x in r+a['unknown']:
  known='label' in x;name=x['name'];y=x if known else extra[name]
  valid=x['status']!='abstain';t=x['te'] if known else x['t'];h=x['h'] if known else x['half'];p=y['pm' if known else 'pi']
  poles.append(dict(name=name,known=known,status=x['status'],reason=x['why'],band_gate=x['okm'] if known else x['band_side_answers'],atlas_dx_px=y['pa'][0],atlas_dy_px=y['pa'][1],joint_dx_px=p[0],joint_dy_px=p[1],delta_alpha_deg=x['t0'][0]-t[0] if valid else None,delta_beta_deg=x['t0'][1]-t[1] if valid else None,half_alpha_deg=h[0] if valid else None,half_beta_deg=h[1] if valid else None))
 for name,y in get(o/'band_catalog.json')['frames'].items():
  for i,b in enumerate(y['bands']):bands.append(dict(name=name,known=y['known'],candidate=i+1,theta_rad=b[0],rho_px=b[1],weight=b[2],line_detector_abstain=y['quality']['abstain']))
 assert len(bands)==456 and len(poles)==19
 if o.name!='reference':
  write(o/'poles_and_corrections.csv',poles);write(o/'band_candidates.csv',bands)
 else:
  assert [str(x) if x is not None else '' for row in poles for x in row.values()]==[v for row in read(o/'poles_and_corrections.csv') for v in row.values()]
 twin=get(o/'twin.json')['runs'];assert len(twin)==440
 print('Twin, earlier line-crossing policy',Counter(x['end'] for x in twin if x['policy']=='merged'))
if __name__=='__main__':
 t128(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'reference')
