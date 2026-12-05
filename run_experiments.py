"""Runs verification, baseline-vs-proposal comparison and sensitivity sweeps.
Outputs: ../results.json and ../figures/*.png"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tweezer_model import *

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
C_BASE, C_PROP, C_REF = "#c0504d", "#1f6fb2", "#999999"
R = {}

def med_iqr(x):
    x = np.asarray(x); return [float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))]

# ------------------------------------------------------------ 1. verification
A = gaussian_beam()
ideal = RealSystem(0, envelope=False, bits=32)
v = {}
v["energy_conservation"] = float(np.sum(np.abs(focal_field(A, np.zeros_like(A)))**2))
x = np.arange(NPIX)
X, _ = np.meshgrid(x, x)
d = 16                                             # grating period [pixels]
blaze = 2 * np.pi * X / d
I = ideal.intensity(A, blaze)
pk = np.unravel_index(np.argmax(I), I.shape)
v["blazed_grating_spot_shift_px"] = int(pk[1] - NPIX // 2)
v["blazed_grating_expected_px"] = NPIX // d       # d sin(theta) = m lambda  ->  shift = N/d
v["blazed_grating_efficiency"] = float(trap_power(I, np.array([pk[0]]), np.array([pk[1]]))[0])
binary = np.where((X // (d // 2)) % 2 == 0, 0, np.pi)
Ib = ideal.intensity(A, binary)
c = NPIX // 2
v["binary_grating_plus1_order"] = float(trap_power(Ib, np.array([c]), np.array([c + NPIX // d]))[0])
v["binary_grating_expected"] = 4 / np.pi**2
# small random phase noise: efficiency  ~ exp(-sigma^2)
sig_list = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
eff_sim = []
for s in sig_list:
    effs = []
    for seed in range(5):
        sysn = RealSystem(0, flicker=s, envelope=False, bits=32, seed=seed)
        Ii = sysn.intensity(A, blaze)
        effs.append(trap_power(Ii, np.array([pk[0]]), np.array([pk[1]]))[0])
    eff_sim.append(float(np.mean(effs)))
v["phase_noise_sigma"] = sig_list
v["phase_noise_eff_sim"] = eff_sim
v["phase_noise_eff_theory_exp(-s^2)"] = [float(np.exp(-s**2)) for s in sig_list]
# 3x3 check
ty3, tx3 = trap_grid(3)
r3 = {}
for name, wtd in [("GS", False), ("WGS", True)]:
    ph, _, _ = gs(A, ty3, tx3, weighted=wtd)
    m = metrics(ideal.intensity(A, ph), ty3, tx3)
    r3[name] = {k: float(val) for k, val in m.items()}
v["array_3x3_ideal"] = r3
R["verification"] = v
print("verification done", v["blazed_grating_spot_shift_px"], v["binary_grating_plus1_order"])

# ------------------------------------------------------------ 2. main comparison 10x10
SEEDS = range(12)
rows = {"GS_reference": [], "baseline_WGS": [], "proposal_feedback": []}
hists = []
for s in SEEDS:
    ref, b, p, h, extra = run_pair(10, ab_rms=0.3, seed=s)
    rows["GS_reference"].append(ref); rows["baseline_WGS"].append(b); rows["proposal_feedback"].append(p)
    hists.append([x["rsd"] for x in h])
    if s == 0:
        keep = extra
main = {}
for k, lst in rows.items():
    main[k] = {m: med_iqr([d_[m] for d_ in lst]) for m in ["rsd", "eff", "usable", "Imin_over_mean"]}
fails = int(sum(1 for d_ in rows["proposal_feedback"] if d_["rsd"] > 0.01))
main["proposal_runs_above_1pct"] = f"{fails}/{len(SEEDS)}"
main["conditions"] = "10x10 traps, 850 nm, 256x256 SLM pixels, 8-bit, smooth aberration 0.3 rad RMS, pixel sinc^2 envelope, measurement noise 0.3 %, 15 feedback rounds, median [IQR] over 12 random starts"
R["main_10x10"] = main
print(json.dumps(main, indent=1))

# Figure: before/after
A_, ty, tx, sysm, ph_gs, ph_prop = keep
_, theta, _ = gs(A_, ty, tx, seed=0, weighted=True)
ph_base = hologram_from(np.ones(len(ty)), theta, ty, tx, A_)
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.3]})
crop = (slice(ty.min() - 6, ty.max() + 7), slice(tx.min() - 6, tx.max() + 7))
for a, ph, title in [(ax[0], ph_base, "Baseline: WGS hologram (no feedback)"), (ax[1], ph_prop, "Proposal: + measurement feedback")]:
    Ii = sysm.intensity(A_, ph)
    a.imshow(Ii[crop], cmap="magma", vmin=0, vmax=np.percentile(Ii[ty, tx], 99) * 1.05)
    m = metrics(Ii, ty, tx)
    a.set_title(f"{title}\nRSD = {m['rsd']*100:.1f} %   efficiency = {m['eff']*100:.0f} %", fontsize=10)
    a.axis("off")
Pb = trap_power(sysm.intensity(A_, ph_base), ty, tx); Pp = trap_power(sysm.intensity(A_, ph_prop), ty, tx)
ax[2].plot(Pb / Pb.mean(), "o", ms=4, color=C_BASE, label="Baseline")
ax[2].plot(Pp / Pp.mean(), "o", ms=4, color=C_PROP, label="Proposal")
ax[2].axhspan(0.99, 1.01, color=C_PROP, alpha=0.12, label="±1 % target")
ax[2].set_xlabel("trap number (10 × 10 = 100)"); ax[2].set_ylabel("trap power / mean")
ax[2].legend(frameon=False, fontsize=9); ax[2].set_title("Each trap's brightness (simulation)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_before_after.png"), dpi=200); plt.close(fig)

# Figure: convergence
fig, a = plt.subplots(figsize=(6, 3.8))
H = np.array(hists) * 100
for hh in H: a.plot(hh, color=C_PROP, alpha=0.25, lw=1)
a.plot(np.median(H, axis=0), color=C_PROP, lw=2.5, label="median of 12 runs")
a.axhline(1, ls="--", color="k", lw=1, label="success criterion 1 %")
a.set_yscale("log"); a.set_xlabel("feedback round (measure → correct)"); a.set_ylabel("intensity RSD [%]")
a.legend(frameon=False); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_convergence.png"), dpi=200); plt.close(fig)
R["convergence_median_rsd_pct"] = [float(x) for x in np.median(H, axis=0)]

# ------------------------------------------------------------ 3. sensitivity sweeps
def sweep(param_list, make_kwargs, seeds=range(8)):
    out = {"param": list(param_list), "base_rsd": [], "prop_rsd": [], "base_eff": [], "prop_eff": [], "ref_rsd": [], "ref_eff": []}
    for p in param_list:
        rr, bb, pp = [], [], []
        for s in seeds:
            ref, b, pr, _, _ = run_pair(seed=s, **make_kwargs(p))
            rr.append(ref); bb.append(b); pp.append(pr)
        out["ref_rsd"].append(med_iqr([x["rsd"] for x in rr])); out["ref_eff"].append(med_iqr([x["eff"] for x in rr]))
        out["base_rsd"].append(med_iqr([x["rsd"] for x in bb])); out["base_eff"].append(med_iqr([x["eff"] for x in bb]))
        out["prop_rsd"].append(med_iqr([x["rsd"] for x in pp])); out["prop_eff"].append(med_iqr([x["eff"] for x in pp]))
        print("  ", p, round(out["base_rsd"][-1][0], 4), round(out["prop_rsd"][-1][0], 4), round(out["prop_eff"][-1][0], 3))
    return out

print("sweep aberration"); S_ab = sweep([0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0], lambda p: dict(ab_rms=p))
print("sweep meas noise"); S_mn = sweep([0.0003, 0.001, 0.003, 0.01, 0.02, 0.05], lambda p: dict(meas_noise=p))
print("sweep N"); S_N = sweep([3, 5, 10, 15, 20], lambda p: dict(n_side=p), seeds=range(5))
print("sweep flicker"); S_fl = sweep([0, 0.05, 0.1, 0.2, 0.3], lambda p: dict(flicker=p), seeds=range(5))
R["sweep_aberration_rad"] = S_ab; R["sweep_measurement_noise"] = S_mn; R["sweep_trap_count_side"] = S_N; R["sweep_slm_flicker_rad"] = S_fl

def band(a, xs, stat, color, label, scale=100):
    m = np.array([s_[0] for s_ in stat]) * scale; lo = np.array([s_[1] for s_ in stat]) * scale; hi = np.array([s_[2] for s_ in stat]) * scale
    a.plot(xs, m, "o-", color=color, label=label); a.fill_between(xs, lo, hi, color=color, alpha=0.15)

fig, ax = plt.subplots(2, 2, figsize=(11, 8))
a = ax[0, 0]; xs = S_ab["param"]
band(a, xs, S_ab["base_rsd"], C_BASE, "Baseline (WGS only)"); band(a, xs, S_ab["prop_rsd"], C_PROP, "Proposal (+ feedback)")
a.axhline(1, ls="--", color="k", lw=1); a.set_yscale("log"); a.set_xlabel("optical aberration [rad RMS]"); a.set_ylabel("intensity RSD [%]")
a.set_title("(a) Uniformity vs aberration"); a.legend(frameon=False, fontsize=9)
a = ax[0, 1]
band(a, xs, S_ab["base_eff"], C_BASE, "Baseline"); band(a, xs, S_ab["prop_eff"], C_PROP, "Proposal")
a.set_xlabel("optical aberration [rad RMS]"); a.set_ylabel("efficiency into traps [%]"); a.set_title("(b) Efficiency vs aberration"); a.legend(frameon=False, fontsize=9)
a = ax[1, 0]; xs = np.array(S_mn["param"]) * 100
band(a, xs, S_mn["prop_rsd"], C_PROP, "Proposal final RSD")
a.plot(xs, xs, ":", color="k", lw=1, label="RSD = measurement error")
a.axhline(1, ls="--", color="k", lw=1); a.set_xscale("log"); a.set_yscale("log")
a.axvspan(0.1, 0.5, color="green", alpha=0.1); a.text(0.11, 0.05, "atoms\n(Chew)", fontsize=9)
a.axvspan(2, 5, color="orange", alpha=0.12); a.text(2.1, 0.06, "camera\n(few %)", fontsize=9)
a.set_xlabel("intensity measurement error [%]"); a.set_ylabel("final RSD [%]"); a.set_title("(c) Feedback is limited by the sensor"); a.legend(frameon=False, fontsize=9, loc="upper left")
a = ax[1, 1]; xs = np.array(S_N["param"]) ** 2
band(a, xs, S_N["base_eff"], C_BASE, "Baseline efficiency"); band(a, xs, S_N["prop_eff"], C_PROP, "Proposal efficiency")
a.set_xscale("log"); a.set_xlabel("number of traps N"); a.set_ylabel("efficiency into traps [%]"); a.set_title("(d) Scaling with trap number"); a.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_sensitivity.png"), dpi=200); plt.close(fig)

# Figure: phase-noise calculus check
fig, a = plt.subplots(figsize=(5.5, 3.8))
ss = np.linspace(0, 1.05, 100)
a.plot(ss, np.exp(-ss**2) * 100, "k-", label=r"theory $\eta \approx e^{-\sigma^2}$")
a.plot(sig_list, np.array(eff_sim) * 100, "o", color=C_PROP, label="simulation")
a.set_xlabel(r"random SLM phase error $\sigma$ [rad]"); a.set_ylabel("efficiency into spot [%]"); a.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_phase_noise_check.png"), dpi=200); plt.close(fig)

with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(R, f, indent=1)
print("done")
