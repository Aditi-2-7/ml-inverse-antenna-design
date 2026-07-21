"""
design_optimizer.py
---------------------
Paper ka predict.py 2 MILLION combinations ko loop karke check karta
tha (CPU par ghanto lagte the). Hum uski jagah scipy ka
`differential_evolution` (ek genetic/evolutionary optimization
algorithm) use karenge jo frozen forward model ko "cost function"
ki tarah use karta hai.

Fayda:
- Seconds mein converge ho jata hai (2 million evaluations ki jagah
  sirf kuch hazaar)
- Koi bhi custom target specify kar sakte hain (jaise "2.4-2.5 GHz
  band, gain >= 9 dBi") -- fixed thresholds mein bandhe nahi hain
- Continuous parameter space explore karta hai (grid ke discrete
  steps ki tarah limited nahi)

Yeh inverse network se milne wale "quick guess" ko bhi refine karne
ke liye use ho sakta hai (best of both worlds -- inverse network se
fast starting point, phir optimizer se fine-tune).
"""

import numpy as np
from scipy.optimize import differential_evolution
from tensorflow import keras

import config as cfg
from data_utils import denormalize_geometry, denormalize_gain, denormalize_s11


def load_forward_model():
    # compile=False -- sirf predict() karna hai, custom loss dubara compile
    # karne ki zaroorat nahi
    return keras.models.load_model(cfg.FORWARD_MODEL_PATH, compile=False)


def make_cost_function(forward_model, target_freq_ghz, target_gain_min):
    """
    Cost function banata hai jo optimizer minimize karega.
    target_freq_ghz: (f_low, f_high) -- jis band mein S11 <= -10dB chahiye
    target_gain_min: minimum acceptable gain (dBi)
    """
    freqs = np.linspace(cfg.FREQ_START, cfg.FREQ_END, cfg.N_S11_POINTS)
    band_mask = (freqs >= target_freq_ghz[0]) & (freqs <= target_freq_ghz[1])

    def cost(geometry_norm):
        geometry_norm = np.clip(geometry_norm, 0, 1).reshape(1, -1)
        pred = forward_model.predict(geometry_norm, verbose=0)[0]

        gain = denormalize_gain(pred[0])
        s11 = denormalize_s11(pred[1:].copy())

        # Penalty 1: target band ke andar S11 -10dB se neeche hona chahiye
        band_s11 = s11[band_mask]
        band_penalty = np.sum(np.maximum(0, band_s11 + 10))  # jitna -10 se upar utni penalty

        # Penalty 2: gain target se kam na ho
        gain_penalty = max(0, target_gain_min - gain) * 10  # gain ko zyada weight

        return band_penalty + gain_penalty

    return cost


def optimize_design(target_freq_ghz=(2.4, 2.5), target_gain_min=9.0, seed=cfg.RANDOM_SEED):
    """
    Main function -- user yahi call karega.
    Return karta hai: best geometry (actual units mein), predicted gain, predicted S11
    """
    forward_model = load_forward_model()
    cost_fn = make_cost_function(forward_model, target_freq_ghz, target_gain_min)

    bounds = [(0, 1)] * cfg.N_PARAMS  # normalized space mein optimize karte hain

    result = differential_evolution(
        cost_fn, bounds, seed=seed, maxiter=100, popsize=20,
        tol=1e-6, mutation=(0.5, 1.5), recombination=0.7, polish=True,
    )

    best_geometry_norm = np.clip(result.x, 0, 1).reshape(1, -1)
    best_geometry = denormalize_geometry(best_geometry_norm)[0]

    pred = forward_model.predict(best_geometry_norm, verbose=0)[0]
    pred_gain = denormalize_gain(pred[0])
    pred_s11 = denormalize_s11(pred[1:].copy())

    return best_geometry, pred_gain, pred_s11, result.fun


if __name__ == "__main__":
    geometry, gain, s11, final_cost = optimize_design(
        target_freq_ghz=(2.4, 2.5), target_gain_min=9.0
    )

    print("\n===== Optimized Design =====")
    for name, val in zip(cfg.PARAM_NAMES, geometry):
        print(f"  {name}: {val:.3f} mm")
    print(f"  Predicted Gain: {gain:.3f} dBi")
    print(f"  Final Cost (0 = perfect match): {final_cost:.4f}")
