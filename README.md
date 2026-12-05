# Uniform Holographic Optical Tweezer Arrays: Measurement-Feedback Correction (Simulation)

**Author:** Donghae Park (Taejae University, Natural Science & Data Science)
**Context:** NS200 *Physics in Modern Society*, Unit 3 project (Fall 2026)

## Question
Holographic optical tweezer arrays use a laser, a phase-only spatial light modulator (SLM) and a lens to trap single atoms for quantum simulation and computing. Small phase errors make the traps unequally bright, so each atom feels a different trap depth and light shift.
**Can feedback from measured trap intensities make a 10 × 10 array uniform to better than 1 % without losing efficiency, and where does it fail?**

## Model
![setup](figures/fig_diagram.png)

Laser (Gaussian beam) → SLM phase (256 × 256 pixels, 8-bit) → lens modeled as a Fourier transform (superposition of all pixel fields) → focal-plane intensity I ∝ |E|².
The "real" system adds errors unknown to the hologram calculation: smooth lens aberration (0.3 rad RMS), the finite-pixel sinc² envelope, and 8-bit quantization.

- **Baseline:** weighted Gerchberg–Saxton (WGS) hologram computed in the ideal model only.
- **Proposal:** the same WGS rule, a ← a·√(⟨I⟩/Iₘ), driven by *measured* trap intensities (0.3 % measurement error), 15 rounds. Follows Chew et al. (2024).

## Verification against known results
| Test | Theory | Simulation |
|---|---|---|
| Energy conservation | 1 | 1.0000 |
| Grating period 16 px → spot shift (d sinθ = mλ) | 16 px | 16 px |
| Binary 0/π grating, +1 order | 4/π² = 40.5 % | 41.0 % |
| Random phase noise σ → efficiency | e^(−σ²) | agrees within 0.1 pp (σ = 0.1–1 rad) |

## Results (10 × 10 traps, median of 12 random starts; simulation, not measured data)
| | Intensity RSD | Efficiency | Usable power* |
|---|---|---|---|
| GS (reference) | 19.7 % | 80.5 % | 50 % |
| Baseline: WGS only | 6.8 % | 79.5 % | 65 % |
| Proposal: + feedback | **0.39 %** | 78.9 % | **78 %** |

*efficiency × (weakest trap / mean): the power left when the weakest trap sets the laser budget. 1 of 12 runs did not converge below 1 %.

![before/after](figures/fig_before_after.png)

## Limits found (sensitivity analysis)
- Final uniformity ≈ measurement error: atom-based sensing (~0.3 %) reaches 0.4 %; camera-level error (2–5 %) stalls at 1.4–3.4 %.
- Feedback recovers uniformity but **not** efficiency lost to aberration (85 % → 40 % at 1 rad RMS).
- Shot-to-shot SLM phase flicker ≥ 0.1 rad breaks the 1 % target.
- At 20 × 20 traps, efficiency drops to 68 % and RSD rises to 1.3 %.

![sensitivity](figures/fig_sensitivity.png)

## Extension: camera first, atoms last (`hybrid.py`)
Camera feedback is fast but stalls at its own ~3 % per-trap bias; atom-based feedback is accurate but slow (~2.5 s per trap per round, scaled from Chew et al.). Starting with 5 camera rounds cuts the atom rounds needed to reach 1 % from 3 to 2 (10 × 10: 12.5 → 8.3 min; 15 × 15: 28 → 19 min). No gain at 5 × 5.

![hybrid](figures/fig_hybrid.png)

## Assumptions
2-D scalar paraxial optics; ideal Fourier-transform lens; error magnitudes are assumed, not measured; trap depth ∝ intensity; atom-based measurement modeled as a sensor with fixed relative error.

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
Code and documentation were written with assistance from Claude (Anthropic). I chose the question, the comparison design and the success criterion, checked the model against analytic results, and interpreted the results.
