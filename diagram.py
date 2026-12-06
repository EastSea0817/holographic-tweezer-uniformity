import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Ellipse
fig, ax = plt.subplots(figsize=(13, 5.2)); ax.set_xlim(0, 13); ax.set_ylim(-0.35, 5.2); ax.axis("off")
red = "#c0392b"; blue = "#1f6fb2"
# laser
ax.add_patch(Rectangle((0.2, 2.2), 1.2, 0.8, color="#444")); ax.text(0.8, 2.6, "Laser\n850 nm", color="w", ha="center", va="center", fontsize=10)
ax.text(0.8, 1.75, "coherent light\n(stimulated emission, L27)", ha="center", fontsize=8.5)
# beam to SLM
for y in np.linspace(2.3, 2.9, 4): ax.plot([1.4, 3.2], [y, y], color=red, lw=1)
# wavefront ticks
for x in np.arange(1.7, 3.2, 0.35): ax.plot([x, x], [2.25, 2.95], color=red, lw=0.6, alpha=0.6)
ax.text(2.3, 3.15, "flat wavefront\n(all in phase)", ha="center", fontsize=8.5)
# SLM
ax.add_patch(Rectangle((3.2, 1.2), 0.35, 2.8, color="#ddd", ec="k"))
rng = np.random.default_rng(3)
for i, y in enumerate(np.linspace(1.25, 3.9, 14)):
    ax.add_patch(Rectangle((3.2, y), 0.35, 0.18, color=plt.cm.twilight(rng.random()), ec="none"))
ax.text(3.37, 4.25, "SLM\n(~10⁶ pixels)", ha="center", fontsize=10, weight="bold")
ax.text(3.37, 0.55, "each pixel delays light:\nΔφ = (2π/λ)·ΔOPL", ha="center", fontsize=9, color=blue)
# diffracted beams
ys_t = [1.3, 2.0, 2.7, 3.4, 4.1]
for yt in ys_t:
    ax.plot([3.55, 6.2], [2.6, 2.6 + (yt - 2.6) * 0.55], color=red, lw=1, alpha=0.8)
ax.text(4.9, 4.15, "different phase slopes\n→ different angles:\nd·sinθ = mλ", ha="center", fontsize=9, color=blue)
# lens
ax.add_patch(Ellipse((6.3, 2.6), 0.35, 3.4, color="#a9d0f5", ec="k")); ax.text(6.3, 4.45, "Lens\n(objective)", ha="center", fontsize=10, weight="bold")
# converge to traps
for yt in ys_t:
    y0 = 2.6 + (yt - 2.6) * 0.55
    for dy in (-0.35, 0, 0.35):
        ax.plot([6.45, 9.3], [y0 + dy, yt], color=red, lw=0.7, alpha=0.6)
# focal plane
ax.plot([9.3, 9.3], [0.9, 4.4], "k--", lw=1); ax.text(9.3, 4.55, "focal plane", ha="center", fontsize=9)
bright = [1.0, 0.93, 1.05, 0.88, 1.0]
for yt, b in zip(ys_t, bright):
    ax.add_patch(Ellipse((9.3, yt), 0.22 * b + 0.08, 0.22 * b + 0.08, color="#f5b041", ec=red))
    ax.plot(9.3, yt, "o", color="k", ms=3.5)
ax.text(9.55, 1.3, "atom", fontsize=8)
ax.text(10.2, 0.45, "trap brightness = |Σ E_pixel|²\nI = ½cε₀|E|²", ha="center", fontsize=9, color=blue)
# feedback loop
arr = FancyArrowPatch((10.0, 3.6), (11.3, 3.6), arrowstyle="-|>", mutation_scale=14, color="k"); ax.add_patch(arr)
ax.add_patch(Rectangle((11.3, 2.95), 1.55, 1.3, color="#eef6ee", ec="#2a9d55"))
ax.text(12.07, 3.6, "measure each\ntrap (camera,\nthen atoms)", ha="center", va="center", fontsize=8.8)
ax.add_patch(Rectangle((11.3, 1.0), 1.55, 1.3, color="#eef6ee", ec="#2a9d55"))
ax.text(12.07, 1.65, "update weights\na ← a·√(⟨I⟩/Iₘ)\nnew hologram", ha="center", va="center", fontsize=8.8)
ax.add_patch(FancyArrowPatch((12.07, 2.95), (12.07, 2.3), arrowstyle="-|>", mutation_scale=14, color="k"))
ax.add_patch(FancyArrowPatch((11.3, 1.4), (3.4, 0.95), arrowstyle="-|>", mutation_scale=14, color="#2a9d55", connectionstyle="arc3,rad=-0.12", ls="--"))
ax.text(5.0, -0.2, "proposal: feedback loop (baseline = no loop)", color="#2a9d55", ha="center", fontsize=9.5, weight="bold")
fig.tight_layout(); fig.savefig("/mnt/project-files/project3/figures/fig_diagram.png", dpi=200)
