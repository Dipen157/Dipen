"""
BL4S Step 1 Forward Sensitivity & Separation Prototype
-----------------------------------------------------
Simulates:
  1. Blank / window-only reference
  2. Mass-equivalent uniform foil (tilt-scaled effective thickness)
  3. Stochastic / porous membrane (thickness-mixture / chord-length variance +
     tilt-dependent pore-occlusion / grazing factor)
Across 5 stage rotation angles alpha, with beam divergence and detector smearing.

Computes per angle:
  - Excess kurtosis delta (membrane vs. uniform foil)
  - Heavy-tail fraction delta (|theta| > k * sigma_core_foil)
  - 1-Wasserstein distance W1 (scipy if available, else empirical fallback)
  - Kolmogorov-Smirnov statistic D_KS

Dependencies: numpy (required), scipy (optional, for exact W1/KS), matplotlib (optional)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import numpy as np

try:
    from scipy.stats import ks_2samp, wasserstein_distance
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


@dataclass(frozen=True)
class SimConfig:
    angles_deg: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 60.0)
    n_events: int = 200_000
    seed: int = 42

    # Beam & detector nuisance parameters (radians)
    beam_div_rad: float = 1.2e-3
    det_sigma_rad: float = 1.0e-3

    # Baseline effective foil scattering scale at alpha = 0 (radians)
    theta0_foil_rad: float = 6.0e-3

    # Tail weight (Moliere-like non-Gaussianity) for uniform foil vs. membrane
    foil_tail_prob: float = 0.04
    foil_tail_scale: float = 3.2

    # Stochastic membrane parameters (matched mean areal mass to foil)
    porosity: float = 0.35                 # phi in [0, 1)
    thickness_cv: float = 0.45             # relative std of effective thickness
    occlusion_strength: float = 0.55       # extra tilt-dependent variance/tail growth
    mem_tail_boost: float = 1.35           # multiplier on heavy-tail scale

    # Tail threshold in units of uniform-foil core width
    tail_sigma_mult: float = 3.0


def _ks_2samp_fallback(a: np.ndarray, b: np.ndarray) -> float:
    a_s = np.sort(a)
    b_s = np.sort(b)
    grid = np.concatenate([a_s, b_s])
    cdf_a = np.searchsorted(a_s, grid, side="right") / a_s.size
    cdf_b = np.searchsorted(b_s, grid, side="right") / b_s.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def _w1_fallback(a: np.ndarray, b: np.ndarray, n_quantiles: int = 2000) -> float:
    q = np.linspace(0.0, 1.0, n_quantiles)
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def excess_kurtosis(x: np.ndarray) -> float:
    mu = np.mean(x)
    Centered = x - mu
    var = np.mean(Centered ** 2)
    if var <= 0.0:
        return 0.0
    return float(np.mean(Centered ** 4) / (var ** 2) - 3.0)


def sample_blank(rng: np.random.Generator, n: int, cfg: SimConfig) -> np.ndarray:
    sigma_bg = np.hypot(cfg.beam_div_rad, cfg.det_sigma_rad)
    return rng.normal(0.0, sigma_bg, size=n)


def sample_mixture_scattering(
    rng: np.random.Generator,
    n: int,
    theta_scale: float,
    tail_prob: float,
    tail_scale: float,
    cfg: SimConfig,
) -> np.ndarray:
    """Projected scattering angle delta_theta = theta_out - theta_in (1D surrogate)."""
    is_tail = rng.random(n) < tail_prob
    core = rng.normal(0.0, theta_scale, size=n)
    tail = rng.normal(0.0, theta_scale * tail_scale, size=n)
    scat = np.where(is_tail, tail, core)

    noise = rng.normal(0.0, np.hypot(cfg.beam_div_rad, cfg.det_sigma_rad), size=n)
    return scat + noise


def sample_uniform_foil(
    rng: np.random.Generator, alpha_rad: float, cfg: SimConfig
) -> np.ndarray:
    cos_a = max(np.cos(alpha_rad), 0.15)
    # Highland-like ~ sqrt(path_length) scaling for projected angle
    scale = cfg.theta0_foil_rad / np.sqrt(cos_a)
    return sample_mixture_scattering(
        rng,
        cfg.n_events,
        theta_scale=scale,
        tail_prob=cfg.foil_tail_prob,
        tail_scale=cfg.foil_tail_scale,
        cfg=cfg,
    )


def sample_stochastic_membrane(
    rng: np.random.Generator, alpha_rad: float, cfg: SimConfig
) -> np.ndarray:
    cos_a = max(np.cos(alpha_rad), 0.15)
    tan_a = np.tan(alpha_rad)

    # Gamma thickness fluctuation with mean 1.0 (mass-matched to uniform foil)
    shape = 1.0 / (cfg.thickness_cv ** 2)
    t_rel = rng.gamma(shape=shape, scale=1.0 / shape, size=cfg.n_events)

    # Tilt-dependent chord/occlusion modulation
    tilt_factor = 1.0 + cfg.occlusion_strength * cfg.porosity * (tan_a ** 2)
    eff_scale = cfg.theta0_foil_rad * np.sqrt(t_rel * tilt_factor / cos_a)

    is_tail = rng.random(cfg.n_events) < min(
        0.95, cfg.foil_tail_prob * (1.0 + 0.8 * cfg.porosity * (1.0 + tan_a))
    )
    core = rng.normal(0.0, eff_scale, size=cfg.n_events)
    tail = rng.normal(
        0.0, eff_scale * cfg.foil_tail_scale * cfg.mem_tail_boost, size=cfg.n_events
    )
    scat = np.where(is_tail, tail, core)

    noise = rng.normal(
        0.0, np.hypot(cfg.beam_div_rad, cfg.det_sigma_rad), size=cfg.n_events
    )
    return scat + noise


def compute_metrics(
    foil: np.ndarray, mem: np.ndarray, tail_sigma_mult: float
) -> dict[str, float]:
    core_std = float(np.std(foil))
    thresh = tail_sigma_mult * core_std

    dk4 = excess_kurtosis(mem) - excess_kurtosis(foil)
    df_tail = float(np.mean(np.abs(mem) > thresh) - np.mean(np.abs(foil) > thresh))

    if HAS_SCIPY:
        w1 = float(wasserstein_distance(foil, mem))
        d_ks = float(ks_2samp(foil, mem).statistic)
    else:
        w1 = _w1_fallback(foil, mem)
        d_ks = _ks_2samp_fallback(foil, mem)

    return {
        "delta_kappa4": dk4,
        "delta_F_tail": df_tail,
        "W1_rad": w1,
        "D_KS": d_ks,
    }


def run_step1(cfg: SimConfig) -> list[dict[str, float]]:
    rng = np.random.default_rng(cfg.seed)
    _ = sample_blank(rng, cfg.n_events, cfg)  # reserved for background subtraction hook

    rows: list[dict[str, float]] = []
    for alpha_deg in cfg.angles_deg:
        alpha_rad = np.deg2rad(alpha_deg)
        foil = sample_uniform_foil(rng, alpha_rad, cfg)
        mem = sample_stochastic_membrane(rng, alpha_rad, cfg)
        metrics = compute_metrics(foil, mem, cfg.tail_sigma_mult)
        rows.append({"alpha_deg": alpha_deg, **metrics})
    return rows


def print_table(rows: list[dict[str, float]]) -> None:
    header = (
        f"{'alpha (deg)':>11} | {'d_kappa4':>10} | {'d_F_tail':>10} | "
        f"{'W1 (mrad)':>10} | {'D_KS':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['alpha_deg']:11.1f} | {r['delta_kappa4']:10.4f} | "
            f"{r['delta_F_tail']:10.4f} | {r['W1_rad']*1e3:10.4f} | "
            f"{r['D_KS']:8.4f}"
        )


def maybe_plot(rows: list[dict[str, float]], out_path: str | None) -> None:
    if not out_path:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot.")
        return

    alphas = [r["alpha_deg"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    specs = [
        ("delta_kappa4", "Delta Excess Kurtosis"),
        ("delta_F_tail", "Delta Tail Fraction"),
        ("W1_rad", "1-Wasserstein W1 (rad)"),
        ("D_KS", "KS Statistic D_KS"),
    ]
    for ax, (key, title) in zip(axes.flat, specs):
        ax.plot(alphas, [r[key] for r in rows], marker="o")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("Rotation angle alpha (deg)")
    axes[1, 1].set_xlabel("Rotation angle alpha (deg)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=200_000)
    parser.add_argument("--porosity", type=float, default=0.35)
    parser.add_argument("--cv", type=float, default=0.45)
    parser.add_argument("--plot", type=str, default=None)
    args = parser.parse_args()

    cfg = SimConfig(
        n_events=args.events,
        porosity=args.porosity,
        thickness_cv=args.cv,
    )
    rows = run_step1(cfg)
    print_table(rows)
    maybe_plot(rows, args.plot)


if __name__ == "__main__":
    main()
