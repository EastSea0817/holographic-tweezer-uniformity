"""Proposal extension: hybrid camera -> atom feedback.
Camera: fast (~1 s/round) but has a fixed per-trap bias of a few % (Chew: camera deviates by a few %).
Atoms : accurate (0.3 % noise) but slow (Chew: ~3 min for 72 atoms -> scaled to N traps).
Question: how many slow atom rounds are needed to reach RSD <= 1 %, with and without a camera pre-correction?"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tweezer_model import *

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE
CAM_BIAS, CAM_NOISE, ATOM_NOISE = 0.03, 0.005, 0.003
T_CAM_S = 1.0
T_ATOM_S = 180.0 / 72          # seconds per trap per atom round (Chew: 3 min for 72 atoms)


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
        I = trap_power(sysm.intensity(A, phase), ty, tx)
        if step == "cam":
            I_meas = I * cam_bias * (1 + CAM_NOISE * rng.standard_normal(I.shape)); t += T_CAM_S
        else:
            I_meas = I * (1 + ATOM_NOISE * rng.standard_normal(I.shape)); t += T_ATOM_S * len(ty)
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
                           camera_round_s=T_CAM_S, atom_round_s_per_trap=T_ATOM_S)}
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

# atom rounds (and minutes) needed to reach <= 1 %
for name, prefix in [("atoms only", []), ("hybrid (camera 5 first)", ["cam"] * 5)]:
    ks = []
    for s in range(10):
        k, _ = atom_rounds_to(prefix, seed=s); ks.append(k if k is not None else np.nan)
    ks = np.array(ks, float)
    res[f"atom_rounds_to_1pct: {name}"] = dict(median=float(np.nanmedian(ks)), failed=int(np.isnan(ks).sum()),
                                                minutes_median=float(np.nanmedian(ks) * T_ATOM_S * 100 / 60))
    print(name, res[f"atom_rounds_to_1pct: {name}"])

# scaling: atom-measurement time saved vs trap number (time per atom round grows with N)
scal = {"n_side": [], "atoms_only_min": [], "hybrid_min": []}
for n in [5, 10, 15]:
    ka, kh = [], []
    for s in range(4):
        for prefix, lst in [([], ka), (["cam"] * 5, kh)]:
            sched = prefix + ["atom"] * 12
            rsd, _, _ = run_schedule(sched, n_side=n, seed=s)
            k0 = len(prefix); hit = [k for k in range(13) if rsd[k0 + k] <= 0.01]
            lst.append(hit[0] if hit else np.nan)
    scal["n_side"].append(n)
    scal["atoms_only_min"].append(float(np.nanmedian(ka) * T_ATOM_S * n * n / 60))
    scal["hybrid_min"].append(float(np.nanmedian(kh) * T_ATOM_S * n * n / 60))
    print(n, scal["atoms_only_min"][-1], scal["hybrid_min"][-1])
res["scaling_minutes_to_1pct"] = scal

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cols = {"camera only (15)": "#e69f00", "atoms only (15)": "#1f6fb2", "hybrid: camera 5 + atoms 10": "#2a9d55"}
for name, c in curves.items():
    ax[0].plot(c * 100, "o-", ms=3, color=cols[name], label=name)
ax[0].axhline(1, ls="--", c="k", lw=1); ax[0].axvline(5, ls=":", c="#2a9d55", lw=1)
ax[0].set_yscale("log"); ax[0].set_xlabel("feedback round"); ax[0].set_ylabel("intensity RSD [%]")
ax[0].set_title("(a) Camera alone stalls at its own error"); ax[0].legend(frameon=False, fontsize=9)
x = np.array(scal["n_side"]) ** 2; wdt = 0.35
ax[1].bar(np.arange(3) - wdt / 2, scal["atoms_only_min"], wdt, color="#1f6fb2", label="atoms only")
ax[1].bar(np.arange(3) + wdt / 2, scal["hybrid_min"], wdt, color="#2a9d55", label="camera first, then atoms")
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([f"{n} traps" for n in x])
ax[1].set_ylabel("atom-measurement time to reach 1 % [min]"); ax[1].set_title("(b) Slow atom time needed"); ax[1].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "fig_hybrid.png"), dpi=200); plt.close(fig)
json.dump(res, open(os.path.join(OUT, "results_hybrid.json"), "w"), indent=1)
