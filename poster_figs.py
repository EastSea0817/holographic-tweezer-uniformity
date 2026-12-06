"""Simplified, large-font figures for the poster (same physics as diagram.py)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Ellipse
OUT = "/mnt/project-files/project3/figures/"
red, blue, green = "#c0392b", "#1f6fb2", "#2a9d55"

# 1. setup diagram
fig, ax = plt.subplots(figsize=(8, 4.0)); ax.set_xlim(0, 8); ax.set_ylim(-0.45, 3.6); ax.axis("off")
ax.add_patch(Rectangle((0.05, 1.45), 1.0, 0.7, color="#444")); ax.text(0.55, 1.8, "Laser\n850 nm", color="w", ha="center", va="center", fontsize=15)
for y in np.linspace(1.55, 2.05, 3): ax.plot([1.05, 2.1], [y, y], color=red, lw=1.5)
ax.add_patch(Rectangle((2.1, 0.75), 0.3, 2.1, color="#ddd", ec="k"))
rng = np.random.default_rng(3)
for y in np.linspace(0.78, 2.7, 11):
    ax.add_patch(Rectangle((2.1, y), 0.3, 0.17, color=plt.cm.twilight(rng.random()), ec="none"))
ax.text(2.25, 3.0, "SLM", ha="center", fontsize=17, weight="bold")
ax.text(2.25, 0.3, "phase delay", ha="center", fontsize=14, color=blue)
ys = [0.8, 1.3, 1.8, 2.3, 2.8]
for yt in ys: ax.plot([2.4, 4.0], [1.8, 1.8 + (yt - 1.8) * 0.5], color=red, lw=1.2, alpha=0.8)
ax.add_patch(Ellipse((4.1, 1.8), 0.28, 2.5, color="#a9d0f5", ec="k")); ax.text(4.1, 3.2, "Lens", ha="center", fontsize=17, weight="bold")
for yt in ys:
    y0 = 1.8 + (yt - 1.8) * 0.5
    for dy in (-0.25, 0.25): ax.plot([4.24, 5.9], [y0 + dy, yt], color=red, lw=0.9, alpha=0.6)
for yt, b in zip(ys, [1.0, 0.85, 1.1, 0.9, 1.0]):
    ax.add_patch(Ellipse((5.95, yt), 0.2 * b + 0.06, 0.2 * b + 0.06, color="#f5b041", ec=red)); ax.plot(5.95, yt, "o", color="k", ms=4)
ax.text(5.95, 3.2, "traps\n(1 atom each)", ha="center", fontsize=14, weight="bold", va="center")
ax.text(5.95, 0.3, "interference", ha="center", fontsize=14, color=blue)
ax.add_patch(Rectangle((6.55, 1.25), 1.4, 1.1, color="#eef6ee", ec=green, lw=2))
ax.text(7.25, 1.8, "measure\neach trap", ha="center", va="center", fontsize=14)
ax.add_patch(FancyArrowPatch((6.15, 1.8), (6.55, 1.8), arrowstyle="-|>", mutation_scale=16, color="k"))
ax.add_patch(FancyArrowPatch((7.25, 1.25), (2.35, 0.6), arrowstyle="-|>", mutation_scale=18, color=green, lw=2, ls="--", connectionstyle="arc3,rad=-0.35"))
ax.text(4.7, -0.3, "my proposal: measurement feedback loop", color=green, ha="center", fontsize=14, weight="bold")
fig.tight_layout(pad=0.2); fig.savefig(OUT + "fig_diagram_poster.png", dpi=200); plt.close(fig)

# 2. why an atom is trapped: intensity -> energy well
x = np.linspace(-2.2, 2.2, 400); I = np.exp(-2 * x**2)
fig, ax = plt.subplots(1, 2, figsize=(8, 2.7))
ax[0].fill_between(x, I, color="#f5b041", alpha=0.6); ax[0].plot(x, I, color=red, lw=2)
ax[0].set_title("light intensity  I", fontsize=15); ax[0].set_xlabel("position", fontsize=13)
ax[1].plot(x, -I, color=blue, lw=2.5); ax[1].plot(0, -1 + 0.09, "o", color="k", ms=12)
ax[1].annotate("", xy=(1.55, -1), xytext=(1.55, 0), arrowprops=dict(arrowstyle="<->", color="k"))
ax[1].text(1.65, -0.5, "depth\n∝ peak I", fontsize=13, va="center")
ax[1].set_title("atom energy  U ∝ −I", fontsize=15); ax[1].set_xlabel("position", fontsize=13)
for a in ax:
    a.set_yticks([]); a.set_xticks([]); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(pad=0.3); fig.savefig(OUT + "fig_trap_well.png", dpi=200); plt.close(fig)
