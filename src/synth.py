"""SYNTHETIC coherence-stack generator.

STRICTLY for testing / demonstrating the pipeline. The arrays produced here are
NOT real Sentinel-1 data and their outputs must NEVER be reported as real results.
Real results come only from ASF-HyP3 coherence (see RUNBOOK.md).

A stack is (T, H, W) interferometric coherence in [0, 1], where index t is the
coherence of the consecutive pair (t-1, t). The last epoch (co_index = T-1) is the
"co-event" step; a known damage_mask receives a sharp coherence drop there to emulate
flood-induced decorrelation. Transient global "rain" dips are injected in the pre-event
period so the model must learn to separate real damage from ordinary variability.

`variant` selects a spatial LAYOUT (damage + recurring-variability locations, baseline
offset) so two distinct 'events' can be generated to test cross-event GENERALIZATION.
The shared temporal dynamics let a model trained on one event forecast the other.
"""
import numpy as np

# variant -> (damage rect, confuser rect) as (r0,r1,c0,c1) fractions, + baseline offset
LAYOUTS = {
    0: dict(dmg=(0.35, 0.70, 0.55, 0.90), conf=(0.05, 0.25, 0.40, 0.75), offset=0.00),
    1: dict(dmg=(0.10, 0.40, 0.12, 0.42), conf=(0.58, 0.85, 0.15, 0.55), offset=-0.05),
}


def _rect(mask, H, W, frac):
    r0, r1, c0, c1 = frac
    mask[int(r0 * H):int(r1 * H), int(c0 * W):int(c1 * W)] = True
    return mask


def generate_synthetic(cfg, seed=None, variant=0):
    s = cfg["synthetic"]
    T, H, W, n_rain = s["T"], s["H"], s["W"], s["n_rain_events"]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    co_index = T - 1
    lay = LAYOUTS.get(variant, LAYOUTS[0])

    # Per-pixel baseline coherence: mostly urban (high), a vegetation band (low) on the left quarter.
    base = rng.uniform(0.55, 0.90, (H, W)) + lay["offset"]
    base[:, : W // 4] = rng.uniform(0.20, 0.45, (H, W // 4)) + lay["offset"]
    base = np.clip(base, 0.05, 0.95)

    seasonal = 0.05 * np.sin(2 * np.pi * np.arange(T) / 12.0)  # mild seasonal cycle
    stack = np.empty((T, H, W), dtype=np.float64)
    for t in range(T):
        noise = rng.normal(0.0, 0.03, (H, W))
        stack[t] = np.clip(base + seasonal[t] + noise, 0.02, 0.98)

    # Transient global coherence dips (e.g., rain) at a few PRE-event epochs — ordinary variability.
    rain_steps = rng.choice(np.arange(2, co_index), size=min(n_rain, co_index - 2), replace=False)
    for t in rain_steps:
        stack[t] = np.clip(stack[t] - rng.uniform(0.05, 0.12), 0.02, 0.98)

    # Recurring-variability "confuser" region: pixels that dip every 4th epoch (INCLUDING the co-event)
    # — a pattern a temporal model can learn but single-pair CCD cannot tell apart from real damage.
    confuser_mask = _rect(np.zeros((H, W), dtype=bool), H, W, lay["conf"])
    n_conf = int(confuser_mask.sum())
    for t in range(T):
        if t % 4 == 3:  # co_index = T-1 = 39 satisfies 39 % 4 == 3, so it dips at the co-event too
            cell = stack[t]
            cell[confuser_mask] = np.clip(rng.uniform(0.25, 0.38, n_conf), 0.02, 0.60)
            stack[t] = cell

    # Injected damage: a rectangular blob, strong coherence drop at the co-event step.
    damage_mask = _rect(np.zeros((H, W), dtype=bool), H, W, lay["dmg"])
    n_dmg = int(damage_mask.sum())
    stack[co_index][damage_mask] = np.clip(rng.uniform(0.10, 0.30, n_dmg), 0.02, 0.50)

    dates = [f"e{t:02d}" for t in range(T)]  # placeholder epoch labels for the synthetic case
    return {
        "stack": stack,
        "damage_mask": damage_mask,
        "confuser_mask": confuser_mask,
        "dates": dates,
        "co_index": co_index,
        "variant": variant,
        "synthetic": True,
    }


def generate_synthetic_rain(cfg, seed=None, variant=0, n_rain=7, co_rain=0.9,
                            dip_scale=0.20, damage_drop=(0.10, 0.20), co_susc_jitter=0.5):
    """SYNTHETIC rain-confounded stack (Phase 1C test case — NEVER a real result).

    Emulates the diagnosed Kerala-2019 failure mode: an explicit rain forcing r[t] in
    [0,1] drives scene-wide coherence dips (dip = dip_scale * r * susceptibility, with
    LOW-baseline pixels more susceptible, as observed in the real data), and the
    CO-EVENT epoch carries a strong rain spike (co_rain) — so single-observable anomaly
    scores light up everywhere and damage discrimination collapses. Two realism details
    keep the confound honest: (a) damage is a RELATIVE extra drop on the same scale as
    the rain dip (matching the real 2019 magnitudes, ~0.08 everywhere), and (b) the
    co-event storm gets a FRESH per-pixel susceptibility perturbation (antecedent-
    moisture effect: the historical rain response does not perfectly predict this
    storm's), so per-pixel variance learned from history cannot fully rescue an
    unconditioned model. A rain-CONDITIONED forecaster that receives r as an exogenous
    channel learns the rain→dip response from the pre-event spikes, forecasts the
    expected dip with a tighter residual, and recovers the damage signal.

    Returns the generate_synthetic dict plus 'rain' [T] (the true forcing, to be passed
    as the covariate) and 'susceptibility' [H, W].
    """
    s = cfg["synthetic"]
    T, H, W = s["T"], s["H"], s["W"]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    co_index = T - 1
    lay = LAYOUTS.get(variant, LAYOUTS[0])

    # Baseline landscape as in generate_synthetic: urban (high coh) + vegetation band (low).
    base = rng.uniform(0.55, 0.90, (H, W)) + lay["offset"]
    base[:, : W // 4] = rng.uniform(0.20, 0.45, (H, W // 4)) + lay["offset"]
    base = np.clip(base, 0.05, 0.95)

    # Explicit rain forcing: several pre-event spikes of varied magnitude (learnable
    # response) + a strong spike AT the co-event (the confound).
    rain = np.zeros(T)
    spike_steps = rng.choice(np.arange(2, co_index - 1), size=min(n_rain, co_index - 3),
                             replace=False)
    rain[spike_steps] = rng.uniform(0.35, 1.0, size=spike_steps.size)
    rain[co_index] = co_rain

    # Susceptibility: low-coherence (vegetated/wet) pixels decorrelate more under rain,
    # mirroring the real 2019 diagnostic. Mild per-pixel randomness.
    susceptibility = np.clip(0.5 + 1.0 * (1.0 - base) + rng.normal(0, 0.05, (H, W)), 0.2, 1.6)

    seasonal = 0.04 * np.sin(2 * np.pi * np.arange(T) / 12.0)
    stack = np.empty((T, H, W), dtype=np.float64)
    for t in range(T):
        noise = rng.normal(0.0, 0.03, (H, W))
        susc_t = susceptibility
        if t == co_index and co_susc_jitter > 0:
            # Fresh storm-specific response (antecedent moisture): history alone can't predict it.
            susc_t = susceptibility * rng.uniform(1 - co_susc_jitter, 1 + co_susc_jitter, (H, W))
        dip = dip_scale * rain[t] * susc_t
        stack[t] = np.clip(base + seasonal[t] + noise - dip, 0.02, 0.98)

    # Injected damage: a RELATIVE extra drop on top of the co-event rain dip, on the same
    # scale as the dip itself — the honest (hard) version of the confound.
    damage_mask = _rect(np.zeros((H, W), dtype=bool), H, W, lay["dmg"])
    n_dmg = int(damage_mask.sum())
    stack[co_index][damage_mask] = np.clip(
        stack[co_index][damage_mask] - rng.uniform(*damage_drop, n_dmg), 0.02, 0.98)

    dates = [f"e{t:02d}" for t in range(T)]
    return {
        "stack": stack,
        "damage_mask": damage_mask,
        "confuser_mask": np.zeros((H, W), dtype=bool),
        "rain": rain,
        "susceptibility": susceptibility,
        "base": base,
        "dates": dates,
        "co_index": co_index,
        "variant": variant,
        "synthetic": True,
    }
