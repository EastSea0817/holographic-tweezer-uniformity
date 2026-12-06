# Uniform Holographic Optical Tweezer Arrays: Measurement-Feedback Correction (Simulation)

**Author:** Donghae Park (Taejae University, Natural Science & Data Science)
**Context:** NS200 *Physics in Modern Society*, Unit 3 project (Fall 2026)

## Question
Holographic optical tweezer arrays use a laser, a phase-only spatial light modulator (SLM) and a lens to trap single atoms for quantum simulation and computing. Small phase errors make the traps unequally bright, so each atom feels a different trap depth and light shift. For red-detuned light the trap depth is proportional to the **peak intensity** at the spot centre (U = −Re(α) I / 2ε₀c), so that is the quantity to make uniform.
**Can feedback from measured trap-centre intensities make a 10 × 10 array's trap depths uniform to better than 1 % without losing efficiency, and where does it fail?**

## Model
![setup](figures/fig_diagram.png)

Laser (Gaussian beam) → SLM phase (256 × 256 pixels, 8-bit) → lens modeled as a Fourier transform (superposition of all pixel fields) → focal-plane intensity I ∝ |E|².
The "real" system adds errors unknown to the hologram calculation: smooth lens aberration (0.3 rad RMS), the finite-pixel sinc² envelope, and 8-bit quantization.

- **Baseline:** weighted Gerchberg–Saxton (WGS) hologram computed in the ideal model only.
- **Proposal:** the same WGS rule, a ← a·√(⟨I⟩/Iₘ), driven by *measured* trap-centre (peak) intensities (0.3 % measurement error), 15 rounds. Follows Chew et al. (2024).
- **Metrics:** trap-depth RSD = spread of the peak intensity at each trap centre (success metric); efficiency = power within a 3 × 3-pixel region around each spot.
- *Version note (Dec 5):* the first version fed back the 3 × 3-region power. That equalized region power (0.39 %) but left the peak intensity at 1.6 %, so the feedback signal was changed to the peak, which is what atoms sense.

## Verification against known results
| Test | Theory | Simulation |
|---|---|---|
| Energy conservation | 1 | 1.0000 |
| Grating period 16 px → spot shift (d sinθ = mλ) | 16 px | 16 px |
| Binary 0/π grating, +1 order | 4/π² = 40.5 % | 41.0 % |
| Random phase noise σ → efficiency | e^(−σ²) | agrees within 0.1 pp (σ = 0.1–1 rad) |

## Results (10 × 10 traps, median of 12 random starts; simulation, not measured data)
| | Trap-depth RSD | Efficiency | Usable power* |
|---|---|---|---|
| GS (reference) | 19.7 % | 80.5 % | 50 % |
| Baseline: WGS only | 6.6 % | 79.4 % | 65 % |
| Proposal: + feedback | **0.37 %** | 78.9 % | **78 %** |

*efficiency × (shallowest trap / mean): an approximate metric for the power left when the shallowest trap sets the laser budget, computed for this fixed 100-trap array. 1 of 12 runs stopped at 3.1 %. After feedback the 3 × 3-region power still varies by 1.6 %, which does not set the depth.

![before/after](figures/fig_before_after.png)

## Limits found (sensitivity analysis)
These thresholds come from this model's assumptions, not from real devices.
- Final uniformity ≈ measurement error: atom-based sensing (~0.3 %) reaches 0.37 %; camera-level error (2–5 %) stalls at 1.4–3.4 %.
- Aberration: median stays < 1 % up to 0.7 rad RMS; at 1 rad, 3 of 8 runs succeed.
- Per-trap weight feedback does **not** recover efficiency lost to aberration (85 % → 41 % at 1 rad RMS). A diagnostic run that subtracts a known static aberration on the SLM restores 85 % (82 % if only 80 % of it is known), so this loss needs wavefront correction, not weight feedback.
- Independent per-pixel phase noise of σ = 0.1 rad gives a median of 1.0 % (3 of 5 runs succeed). This is a worst case and is not directly comparable to a datasheet flicker value, since a phase common to all pixels does not change the traps.
- Trap number: 4 of 5 runs reach ≤ 1 % at 15 × 15, 2 of 5 at 20 × 20 (median 2.4 %); efficiency drops to 68 %.

![sensitivity](figures/fig_sensitivity.png)

## Extension: camera first, atoms last (`hybrid.py`)
Camera feedback is fast but stalls at its own ~3 % per-trap bias (3.1 %); atom-based feedback is accurate but each round is slow. Starting with 5 camera rounds cuts the atom rounds needed to reach 1 % from 3 to 2 at 10 × 10 (median of successful runs; both methods succeed in 7 of 8 starts). At 15 × 15 successful runs also go 3 → 2, but the hybrid succeeds less often (6/8 vs 7/8) and both end near 0.6 %, so this needs further testing. No gain at 5 × 5 (8/8 each). The saving is counted in rounds, not minutes: Chew et al. report only the total time of their atom stage (3 min for 4 % → 0.3 %, atoms measured in parallel), not a time per round.

![hybrid](figures/fig_hybrid.png)

## Assumptions
2-D scalar paraxial optics; ideal Fourier-transform lens; error magnitudes are assumed, not measured; trap depth ∝ peak intensity; atom-based measurement modeled as a sensor with 0.3 % random error, the camera as a fixed 3 % per-trap bias; no absolute timing.

## Run
```bash
pip install -r requirements.txt
python run_experiments.py   # ~4 min; writes results.json and figures/
python hybrid.py            # ~2 min; camera-then-atom extension
```
Or open `tweezer_colab.ipynb` in Google Colab.

## References
1. Y. T. Chew et al., "Ultraprecise holographic optical tweezer array," *Phys. Rev. A* **110**, 053518 (2024). arXiv:2407.20699
2. H. J. Manetsch et al., "A tweezer array with 6100 highly coherent atomic qubits," *Nature* **647**, 60 (2025). arXiv:2403.12021
3. A. Wen et al., "Intensity limits for phase-only holographic optical-tweezer arrays," arXiv:2611.10302 (preprint).
4. R. W. Gerchberg and W. O. Saxton, *Optik* **35**, 237 (1972).

## AI use
Code and documentation were written with assistance from Claude (Anthropic); a ChatGPT review of the draft led to the trap-depth metric and timing corrections. I chose the question, the comparison design and the success criterion, checked the model against analytic results, and interpreted the results.
