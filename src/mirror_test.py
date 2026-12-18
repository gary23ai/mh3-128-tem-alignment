"""Why is "mirror + 15 deg" accepted? Written and committed before running.
Hypothesis: [110] has a mirror plane. phi0 = 98.5 deg (fitted by the band indexing, independent of the atlas) puts it 8.5 deg from the
vertical, so a left-right flip followed by a 17 deg rotation maps the crystal onto itself and gives a legitimate pattern.
Predictions: (1) the atlas score, scanned over the rotation angle, peaks near 17 deg; (2) the pole located in the flipped pattern is the
flipped pole. If either fails, these are false acceptances."""
import sys, json
from multiprocessing import Pool
import numpy as np
from merged import radon, load, ser
from validate import pairwise, region, PPD
from atlas import Frame
from prep import C0
import extra

if __name__ == "__main__":
    out = sys.argv[1]; Pk = [p for p in load() if p.known]; A = [0, 5, 9, 11, 13, 15, 17, 19, 21, 23, 25, 30, 40]
    with Pool(8) as po: bk = po.map(radon, [p.image for p in Pk]); kn = po.map(Frame, Pk)
    h = [i for i, f in enumerate(kn) if not f.haadf]; P = np.zeros((len(kn),) * 2); P[np.ix_(h, h)] = pairwise([kn[i] for i in h]); extra.G.update(kn=kn, bk=bk, P=P)
    with Pool(4) as po: extra.G["mods"] = {k: (a, i) for k, a, i in po.map(extra.model, range(4))}
    jobs = [(region(f.t), p.name, p.image, m) for f, p in zip(kn, Pk) for m in ["true"] + [f"mir_rot{a}" for a in A]]
    with Pool(8) as po: R = po.map(extra.one, jobs, chunksize=4)
    W = Pk[0].image.shape[1]; true = {r["name"]: r for r in R if r["mode"] == "true"}; rows = []
    for r in R:
        if r["mode"] == "true": continue
        a = float(r["mode"][7:]); c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); d = np.array(true[r["name"]]["pa"]); q = np.array([W - 1 - 2 * C0[0] - d[0], d[1]]); want = np.array([c * q[0] - s * q[1], s * q[0] + c * q[1]])
        rows.append(dict(name=r["name"], haadf=r["haadf"], angle=a, gap=r["gap"], gap_true=true[r["name"]]["gap"], pole_error_deg=float(np.hypot(*(np.array(r["pa"]) - want)) / PPD), off_axis_deg=float(np.hypot(*d) / PPD)))
    S = []
    for a in A:
        q = [x for x in rows if x["angle"] == a]; S.append(dict(angle=a, median_gap_ratio=float(np.median([x["gap"] / x["gap_true"] for x in q])), median_pole_error=float(np.median([x["pole_error_deg"] for x in q])), max_pole_error=float(np.max([x["pole_error_deg"] for x in q])))); print({k: round(v, 3) for k, v in S[-1].items()})
    best = [max((x for x in rows if x["name"] == n), key=lambda x: x["gap"])["angle"] for n in true]; print("best angle per frame", sorted(best), "median", np.median(best)); json.dump(dict(scan=S, best_angle=best, rows=rows), open(out + "/mirror_test.json", "w"), default=ser, indent=1)
