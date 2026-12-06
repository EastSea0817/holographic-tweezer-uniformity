"""Proposal extension: hybrid camera -> atom feedback.
Camera: fast (~1 s/round) but has a fixed per-trap bias of a few % (Chew: camera deviates by a few %).
Atoms : accurate (0.3 % noise) but slow. Chew et al. report 3 min of experimental time for the WHOLE
        4 % -> 0.3 % atom-based optimisation of 72 atoms, measured in parallel; the number of rounds is not
        stated. So we do NOT convert to minutes per atom: the result is counted in atom rounds.
Question: how many slow atom rounds are needed to reach depth RSD <= 1 % (and <= 0.5 %),
with and without a camera pre-correction?"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tweezer_model import *

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..")
CAM_BIAS, CAM_NOISE, ATOM_NOISE = 0.03, 0.005, 0.003



def run_schedule(schedule, n_side=10, ab_rms=0.3, seed=0, gain=0.6):
    """schedule: list like ['cam']*5 + ['atom']*3. Returns RSD after each round and time spent."""
    A = gaussian_beam(); ty, tx = trap_grid(n_side)
    sysm = RealSystem(ab_rms=ab_rms, seed=seed)
    rng = np.random.default_rng(seed + 99)
    cam_bias = 1 + CAM_BIAS * rng.standard_normal(len(ty))       # fixed systematic camera error
    _, theta, _ = gs(A, ty, tx, seed=seed, weighted=True)
    w = np.ones(len(ty)); rsd = []; t = 0.0
    phase = hologram_from(w, theta, ty, tx, A)
    rsd.append(metrics(sysm.intensity(A, phase), ty, tx)["rsd"])
    for step in schedule:
        I = trap_depth(sysm.intensity(A, phase), ty, tx)
        if step == "cam":
            I_meas = I * cam_bias * (1 + CAM_NOISE * rng.standard_normal(I.shape))
        else:
            I_meas = I * (1 + ATOM_NOISE * rng.standard_normal(I.shape)); t += 1
        w = w * (np.mean(I_meas) / I_meas) ** (gain / 2)
        phase = hologram_from(w, theta, ty, tx, A)
        rsd.append(metrics(sysm.intensity(A, phase), ty, tx)["rsd"])
    eff = metrics(sysm.intensity(A, phase), ty, tx)["eff"]
    return np.array(rsd), t, eff


def atom_rounds_to(schedule_prefix, target=0.01, max_atom=12, seed=0):
    sched = schedule_prefix + ["atom"] * max_atom
    rsd, _, _ = run_schedule(sched, seed=seed)
    k0 = len(schedule_prefix)
    for k in range(max_atom + 1):
        if rsd[k0 + k] <= target:
            return k, rsd
    return None, rsd


res = {"assumptions": dict(camera_bias=CAM_BIAS, camera_noise=CAM_NOISE, atom_noise=ATOM_NOISE,
                           time_unit="atom rounds (atoms measured in parallel; minutes per round not stated in Chew et al.)")}
strategies = {"camera only (15)": ["cam"] * 15, "atoms only (15)": ["atom"] * 15,
              "hybrid: camera 5 + atoms 10": ["cam"] * 5 + ["atom"] * 10}
curves = {}
for name, sch in strategies.items():
    rs, ts, es = [], [], []
    for s in range(10):
        r, t, e = run_schedule(sch, seed=s); rs.append(r); ts.append(t); es.append(e)
    curves[name] = np.median(rs, axis=0)
    res[name] = dict(final_rsd_median=float(np.median([r[-1] for r in rs])), eff_median=float(np.median(es)))
    print(name, res[name])

# atom rounds needed to reach the targets, vs trap number
def rounds_needed(prefix, n_side, seed, target):
    rsd, _, _ = run_schedule(prefix + ["atom"] * 12, n_side=n_side, seed=seed)
    k0 = len(prefix); hit = [k for k in range(13) if rsd[k0 + k] <= target]
    return hit[0] if hit else np.nan

scal = {"n_traps": [], "seeds": 8}
for target in [0.01, 0.005]:
    scal[f"atoms_only_{target}"] = []; scal[f"hybrid_{target}"] = []
for n in [5, 10, 15]:
    scal["n_traps"].append(n * n)
    for target in [0.01, 0.005]:
        ka = [rounds_needed([], n, s, target) for s in range(8)]
        kh = [rounds_needed(["cam"] * 5, n, s, target) for s in range(8)]
        scal[f"atoms_only_{target}"].append([float(np.nanmedian(ka)), int(np.isnan(ka).sum())])
        scal[f"hybrid_{target}"].append([float(np.nanmedian(kh)), int(np.isnan(kh).sum())])
    print(n * n, {k: v[-1] for k, v in scal.items() if isinstance(v, list) and k != "n_traps"})
res["atom_rounds_to_target"] = scal

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cols = {"camera only (15)": "#e69f00", "atoms only (15)": "#1f6fb2", "hybrid: camera 5 + atoms 10": "#2a9d55"}
for name, c in curves.items():
    ax[0].plot(c * 100, "o-", ms=3, color=cols[name], label=name)
ax[0].axhline(1, ls="--", c="k", lw=1); ax[0].axvline(5, ls=":", c="#2a9d55", lw=1)
ax[0].set_yscale("log"); ax[0].set_xlabel("feedback round"); ax[0].set_ylabel("trap-depth RSD [%]")
ax[0].set_title("(a) Camera alone stalls at its own error"); ax[0].legend(frameon=False, fontsize=9)
wdt = 0.35; xs = np.arange(len(scal["n_traps"]))
a_ = [v[0] for v in scal["atoms_only_0.01"]]; h_ = [v[0] for v in scal["hybrid_0.01"]]
ax[1].bar(xs - wdt / 2, a_, wdt, color="#1f6fb2", label="atoms only")
ax[1].bar(xs + wdt / 2, h_, wdt, color="#2a9d55", label="camera first, then atoms")
ax[1].set_xticks(xs); ax[1].set_xticklabels([f"{n} traps" for n in scal["n_traps"]])
ax[1].set_ylabel("slow atom rounds to reach 1 %"); ax[1].set_title("(b) Atom rounds needed (median of 8)"); ax[1].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "fig_hybrid.png"), dpi=200); plt.close(fig)
json.dump(res, open(os.path.join(OUT, "results_hybrid.json"), "w"), indent=1)
