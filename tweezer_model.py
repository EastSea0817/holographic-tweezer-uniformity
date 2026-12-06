"""
NS200 Project 3 - Holographic optical tweezer array model
Baseline (GS hologram from an ideal model)  vs.  Proposal (WGS + measurement feedback)
Same optical model, same input power for both.

Physics used
  (1) dphi = 2*pi/lambda * dOPL        SLM pixel delays light -> phase
  (2) E_focal = sum_j E_j exp(i phi_j)  superposition of all pixel fields (lens = Fourier transform)
  (3) I = 1/2 c eps0 |E|^2             intensity ~ |field|^2
  (4) d sin(theta) = m lambda          grating period sets trap position
Author: Donghae Park (with AI assistance, see report)
"""
import numpy as np

NPIX = 256            # SLM pixels per side used in the model
LAM = 850e-9          # wavelength [m]
PITCH = 12.5e-6       # SLM pixel pitch [m] (Hamamatsu LCOS-SLM class)


# ---------------------------------------------------------------- optics
def gaussian_beam(npix=NPIX, w_frac=0.35):
    """Input laser amplitude on the SLM, normalised to total power 1."""
    x = np.arange(npix) - npix / 2
    X, Y = np.meshgrid(x, x)
    A = np.exp(-(X**2 + Y**2) / (w_frac * npix) ** 2)
    return A / np.sqrt(np.sum(A**2))


def focal_field(A, phase):
    """Lens performs a Fourier transform: every pixel's field adds up at each focal point."""
    return np.fft.fftshift(np.fft.fft2(A * np.exp(1j * phase), norm="ortho"))


def pixel_envelope(npix=NPIX):
    """Finite pixel size -> sinc^2 envelope: traps far from centre get dimmer (real-system effect)."""
    f = np.fft.fftshift(np.fft.fftfreq(npix))          # cycles / pixel, -0.5..0.5
    s = np.sinc(f)                                        # np.sinc(x) = sin(pi x)/(pi x)
    return np.outer(s, s) ** 2


def smooth_aberration(rms, seed, npix=NPIX, corr=40):
    """Smooth random phase error (lens aberrations, SLM flatness) with given RMS [rad]."""
    if rms == 0:
        return np.zeros((npix, npix))
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((npix, npix))
    k = np.fft.fftfreq(npix)
    KX, KY = np.meshgrid(k, k)
    filt = np.exp(-(KX**2 + KY**2) * (corr**2))
    ab = np.real(np.fft.ifft2(np.fft.fft2(noise) * filt))
    ab -= ab.mean()
    return ab / ab.std() * rms


def quantize(phase, bits=8):
    levels = 2**bits
    p = np.mod(phase, 2 * np.pi)
    return np.round(p / (2 * np.pi) * levels) % levels * (2 * np.pi / levels)


# ---------------------------------------------------------------- targets
def trap_grid(n_side, spacing=8, npix=NPIX, offset=(16, 16)):
    """n_side x n_side square array, shifted away from the zero order (centre)."""
    c = npix // 2
    idx = (np.arange(n_side) - (n_side - 1) / 2) * spacing
    ys, xs = np.meshgrid(idx + c + offset[0], idx + c + offset[1], indexing="ij")
    return ys.astype(int).ravel(), xs.astype(int).ravel()


# ---------------------------------------------------------------- real system
class RealSystem:
    """What the 'experiment' sees: hologram + aberration + 8-bit SLM + pixel envelope."""

    def __init__(self, ab_rms=0.0, flicker=0.0, seed=0, bits=8, envelope=True):
        self.ab = smooth_aberration(ab_rms, seed)
        self.flicker = flicker
        self.bits = bits
        self.env = pixel_envelope() if envelope else np.ones((NPIX, NPIX))
        self.rng = np.random.default_rng(seed + 1000)

    def intensity(self, A, phase):
        ph = quantize(phase, self.bits) + self.ab
        if self.flicker > 0:
            ph = ph + self.flicker * self.rng.standard_normal(ph.shape)
        E = focal_field(A, ph)
        return np.abs(E) ** 2 * self.env          # I ~ |E|^2  (power per focal pixel)


# ---------------------------------------------------------------- algorithms
def gs(A, ty, tx, iters=60, seed=0, weighted=False):
    """Gerchberg-Saxton (weighted=False) or weighted GS (weighted=True) in the IDEAL model.
    Returns SLM phase and the far-field phases theta_m at the traps."""
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, A.shape)
    w = np.ones(len(ty))
    for _ in range(iters):
        E = focal_field(A, phase)
        amp = np.abs(E[ty, tx])
        if weighted:
            w *= np.mean(amp) / amp                       # dim trap -> larger weight
        theta = np.angle(E[ty, tx])
        T = np.zeros_like(E)
        T[ty, tx] = w * np.exp(1j * theta)
        back = np.fft.ifft2(np.fft.ifftshift(T), norm="ortho")
        phase = np.angle(back)
    return phase, theta, w


def hologram_from(target_amp, theta, ty, tx, A=None, inner=15):
    """Phase-fixed hologram (Chew eq. 3-5): trap phases theta_m stay fixed; a short weighted
    inner loop in the ideal model makes the trap amplitudes follow target_amp."""
    g = target_amp.copy()
    for _ in range(inner):
        T = np.zeros((NPIX, NPIX), complex)
        T[ty, tx] = g * np.exp(1j * theta)
        phase = np.angle(np.fft.ifft2(np.fft.ifftshift(T), norm="ortho"))
        if A is None:
            break
        amp = np.abs(focal_field(A, phase)[ty, tx])
        ratio = (amp / amp.mean()) / (target_amp / target_amp.mean())
        g = g / ratio
    return phase


def feedback_wgs(A, ty, tx, system, rounds=15, meas_noise=0.003, seed=0, gain=0.6):
    """Proposal: WGS, then measure trap intensities in the real system and correct (Chew eq. 5).
    meas_noise = relative error of each intensity measurement (atoms ~0.3 %, camera ~ few %)."""
    rng = np.random.default_rng(seed + 7)
    _, theta, _ = gs(A, ty, tx, seed=seed, weighted=True)
    w = np.ones(len(ty))                      # desired relative amplitude of each trap
    history = []
    for _ in range(rounds + 1):
        phase = hologram_from(w, theta, ty, tx, A)
        I_full = system.intensity(A, phase)
        I = trap_depth(I_full, ty, tx)          # atoms sense the intensity at their own position
        history.append(metrics(I_full, ty, tx))
        I_meas = I * (1 + meas_noise * rng.standard_normal(I.shape))
        w = w * (np.mean(I_meas) / I_meas) ** (gain / 2)   # a <- a * sqrt(<I>/I_m)
    return phase, history


# ---------------------------------------------------------------- metrics
def trap_power(I_full, ty, tx, r=1):
    """Power in each trap = sum over the (2r+1)^2 focal pixels around the spot centre."""
    P = np.zeros(len(ty))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            P += I_full[ty + dy, tx + dx]
    return P


def trap_depth(I_full, ty, tx):
    """Peak intensity at each trap centre. Trap depth U = -Re(alpha) I / (2 eps0 c) is proportional
    to THIS (not to the power collected around the spot), so uniformity is judged on it."""
    return I_full[ty, tx]


def metrics(I_full, ty, tx):
    D = trap_depth(I_full, ty, tx)
    P = trap_power(I_full, ty, tx)
    rsd = D.std() / D.mean()                    # trap-depth uniformity (lower = better)  <- success metric
    rsd_region = P.std() / P.mean()             # spread of power collected in 3x3 region (secondary)
    eff = P.sum()                               # fraction of input power in the trap regions (P_in = 1)
    usable = eff * D.min() / D.mean()           # power usable when the shallowest trap sets the budget
    return dict(rsd=rsd, rsd_region=rsd_region, eff=eff, usable=usable, Imin_over_mean=D.min() / D.mean())


def run_pair(n_side=10, ab_rms=0.3, flicker=0.0, meas_noise=0.003, seed=0, rounds=15):
    """gs   : plain GS (reference)
    base : BASELINE  = WGS computed in the ideal model only (today's standard numerical hologram)
    prop : PROPOSAL  = same WGS + measurement feedback in the real system"""
    A = gaussian_beam()
    ty, tx = trap_grid(n_side)
    sysm = RealSystem(ab_rms=ab_rms, flicker=flicker, seed=seed)
    ph_gs, _, _ = gs(A, ty, tx, seed=seed, weighted=False)
    ref = metrics(sysm.intensity(A, ph_gs), ty, tx)
    ph_prop, hist = feedback_wgs(A, ty, tx, sysm, rounds=rounds, meas_noise=meas_noise, seed=seed)
    base, prop = hist[0], hist[-1]            # round 0 = WGS hologram before any feedback
    return ref, base, prop, hist, (A, ty, tx, sysm, ph_gs, ph_prop)
