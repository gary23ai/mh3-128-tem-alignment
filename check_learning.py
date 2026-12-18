"""Recompute reported learning comparisons without downloading the raw scans."""
import sys,csv,json
from pathlib import Path
from statistics import mean
K='1.28'
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'extension/evidence'
def table(f):
    with (root/f).open(encoding='utf8') as file:return list(csv.DictReader(file))
def data(f):return json.loads((root/f).read_bytes())
def t128():
    for name in ['twin','dynamic','cross','matrix']:
        path=root/name/'episodes.jsonl'
        if not path.exists() and name in ('matrix','cross'):continue
        rows=list(map(json.loads,path.read_text().splitlines()))
        assert len(rows)==len(set((r['scenario'],r['k'],r['adaptive']) for r in rows))
        for tag in sorted({r['adaptive'] for r in rows}):
            q=[r for r in rows if r['adaptive']==tag]
            assert all(r['images']==len(r['trace']) and r['images']<=8 for r in q)
            print(name,tag,'frames',sum(r['images'] for r in q),'success',sum(r['end']=='aligned' for r in q),'of',len(q),'false stops',sum(r['end']=='false stop' for r in q))
if __name__=='__main__':t128()
