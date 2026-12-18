"""Headline figure, v2: one Unknown frame, real vs wrong patterns, held-out errors with wrong-direction counts."""
import sys, json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from atlas import load
from prep import C0
from validate import PPD
out = sys.argv[1]; J = json.load(open(out + "/merged.json")); V = json.load(open(out + "/v2.json")); X = json.load(open(out + "/extra.json")); T = V["table"]; S = V["headline"]
BL, LB, OR, GR, INK, MUT = "#257de0", "#9dc8f7", "#f47230", "#8a8984", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": MUT, "text.color": INK, "axes.titlelocation": "left"})
fig, ax = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw=dict(width_ratios=[1, 1.25, 1.25]))
u = next(u for u in X["unknown"] if "23.33.54" in u["name"]); ub = next(q for q in J["unknown"] if q["name"] == u["name"]); im = next(p.image for p in load() if p.name == u["name"])
a = ax[0]; a.imshow(np.log(np.clip(im, 0, None) + 10), cmap="gray")
for th, rho, w in sorted(ub["bands"], key=lambda b: -b[2])[:12]:
    n = np.array([np.cos(th), np.sin(th)]); t = np.array([-n[1], n[0]]); p = C0 + rho * n; a.plot(*np.c_[p - 170 * t, p + 170 * t], color=BL, lw=1, alpha=.7)
a.plot(*(C0 + u["pa"]), "o", ms=13, mfc="none", mec=OR, mew=2.2, label="pole, atlas"); a.plot(*(C0 + u["pi"]), "x", ms=10, mew=2.2, color=BL, label="pole, joint band inversion")
a.set(xlim=(C0[0] - 140, C0[0] + 140), ylim=(C0[1] + 140, C0[1] - 140)); a.axis("off"); a.legend(loc="lower left", fontsize=9, labelcolor=INK)
a.set_title(f"Unknown 23.33.54: pole {np.hypot(*u['pa']) / PPD:.1f}° off axis,\nmethods differ by {u['disi']:.2f}°")
a = ax[1]; R = [r for r in V["rows"] if r["proto"] == "LRO" and r["side"] == S]; W = X["wrong"]
for ok, m, l in ((True, "o", "real frame"), (False, "D", "real, band detector refuses")): a.plot([r["gap"] for r in R if r["okm"] == ok], [r["dis"] for r in R if r["okm"] == ok], m, ms=9, mfc=BL, mec="w", label=l)
a.plot([max(w["gap"], .05) for w in W], [w["disi"] for w in W], "o", ms=5, mfc=GR, mec="w", mew=.5, zorder=1, label="wrong pattern (mirrored, rotated, no bands)")
a.set(xscale="log", yscale="log", ylim=(.03, None), xlabel="atlas score (log-likelihood gap)", ylabel="distance between atlas and band pole (deg)"); a.legend(fontsize=8, loc="lower left", frameon=False)
a.set_title(f"{T['wrong ' + S]['full_rule']} of {len(W)} wrong patterns accepted,\n{sum(r['status'] != 'abstain' for r in R)} of {len(R)} real frames answered")
a = ax[2]; e = lambda k: T[k]
c = V["ci"]["LRO"]; bars = [("Mean tilt", GR, c["mean_tilt"], c["mean_tilt"]["wrong>0.25"]), ("Bands, line crossing", LB, c["bands_line_crossing"], T["LRO pole all bands"]["wrong>0.25"]), ("Bands, joint inversion", "#1baf7a", c["bands_joint_inversion"], T[f"LRO {S} all bands"]["wrong>0.25"]), ("Atlas", BL, c["atlas"], T["LRO pole all atlas"]["wrong>0.25"]), ("Merged", OR, c["merged"], T[f"LRO {S} all ensemble"]["wrong>0.25"])]
for j, (n, c, v, w) in enumerate(bars):
    x = np.arange(2) * 1.15 + (j - 2) * .21; m = np.array(v["mae"]); ci = np.array(v["ci"]); a.bar(x, m, .19, color=c, label=n); a.errorbar(x, m, yerr=[m - ci[:, 0], ci[:, 1] - m], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    for k in (0, 1): a.annotate(f"{m[k]:.2f}\n{w[k]}", (x[k], ci[k, 1] + .03), ha="center", va="bottom", fontsize=8)
a.set_xticks([0, 1.15], ["stage α", "stage β"]); a.set(ylabel="mean absolute error (deg)", ylim=(0, 5.6)); a.set_title(f"Held-out tilt regions, all {len(R)} frames (95% CI);\nsecond number = moves in the wrong direction"); a.legend(frameon=False)
fig.tight_layout(); __import__("os").makedirs(out + "/figures", exist_ok=True); fig.savefig(out + "/figures/fig1_headline.png", dpi=150)

# figure 2: closed loop in the digital twin
B = json.load(open(out + "/twin.json"))["runs"]; SC = ["halo visible", "HAADF in (disk only)", "beta gain wrong x0.5", "atlas origin 6.6 deg wrong"]; NM = dict(zip(SC, ["Halo visible", "HAADF detector in", "β gain wrong ×0.5", "Atlas origin 6.6° wrong"])); PN = dict(bands="bands", atlas="atlas, no checks", merged="merged")
fig, a = plt.subplots(figsize=(10, 5.2)); y = 0; yt = []
for s in SC:
    a.text(0, y - .62, NM[s], fontweight="bold", va="center")
    for p in ("bands", "atlas", "merged"):
        q = [r for r in B if r["scenario"] == s and r["policy"] == p]
        if not q: continue
        x = 0
        for e, c in (("aligned", BL), ("handed over", "#c3c2b7"), ("false stop", "#d03b3b")):
            n = sum(r["end"] == e for r in q)
            if n:
                a.barh(y, n, left=x, height=.72, color=c, edgecolor="w", lw=1.5); n > 1 and a.text(x + n / 2, y, str(n), ha="center", va="center", color=INK if e == "handed over" else "w", fontsize=9); x += n
        m = [r["images"] for r in q if r["end"] == "aligned"]; a.text(41, y, f"{np.mean(m):.1f} images" if m else "never aligned", va="center", fontsize=9, color=MUT); yt.append((y, PN[p])); y += 1
    y += 1.05
a.set_yticks([v[0] for v in yt], [v[1] for v in yt]); a.invert_yaxis(); a.set(xlim=(0, 47), xticks=[0, 10, 20, 30, 40], xlabel="simulated alignment runs (40 random starts)"); a.tick_params(axis="y", length=0)
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=c, label=l) for l, c in (("aligned within 0.15°", BL), ("handed to the operator", "#c3c2b7"), ("stopped, wrongly calling it aligned", "#d03b3b"))], loc="lower center", bbox_to_anchor=(.45, 1.06), ncol=3, frameon=False); a.set_title("Digital twin: the cross-check turns 40 false stops into 0")
fig.tight_layout(); fig.savefig(out + "/figures/fig2_closed_loop.png", dpi=150)

# figure 3: the symmetry test
M = json.load(open(out + "/mirror_test.json")); fig, ax = plt.subplots(1, 2, figsize=(10, 4)); x = [s["angle"] for s in M["scan"]]
for a, k, t, yl in ((ax[0], "median_gap_ratio", "The score peaks where crystal symmetry predicts", "atlas score / score of the real frame"), (ax[1], "median_pole_error", "and the pole lands on the mirrored pole", "distance to mirrored pole (deg)")):
    a.axvline(2 * (98.5 - 90), color=OR, lw=2, label="predicted from the band angles: 17°"); a.plot(x, [s[k] for s in M["scan"]], "-o", color=BL, lw=2, ms=6, label="median of 17 frames"); a.set(xlabel="rotation after a left-right flip (deg)", ylabel=yl, ylim=(0, None)); a.set_title(t, fontsize=11)
ax[1].legend(frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(out + "/figures/fig3_symmetry.png", dpi=150)
