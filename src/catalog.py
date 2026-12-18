"""Export both unlabeled frames as well as all 17 known frames. Never override abstentions."""
from pathlib import Path
import sys,json

import numpy as np
from merged import load,radon,ser
from prep import C0
o=Path('results')
known=json.loads((o/'merged.json').read_bytes())['bands']
all_frames={}
for p in load():
 b=radon(p.image)
 if p.known:
  assert p.name in known and np.allclose(b['bands'],known[p.name],atol=1e-7,rtol=0.)
 all_frames[p.name]=dict(known=p.known,line_pole_offset_from_C0_px=b['fixed'],quality=b['q'],bands=b['bands'])
 print(p.name,len(b['bands']),b['ok'],flush=True)
assert len(all_frames)==19 and len(known)==17
(o/'band_catalog.json').write_text(json.dumps(dict(C0_px=C0,frames=all_frames),default=ser,indent=1))
