"""
visualize_design.py
---------------------
Yeh script tumhare optimize kiye hue design ka POORA S11 curve
plot karke dikhata hai -- sirf numbers nahi, ek proper graph.

Run: python visualize_design.py
"""

import numpy as np
import matplotlib.pyplot as plt

import config as cfg
from design_optimizer import optimize_design


def main():
    # Apna target yahan set karo (jo main.py mein bhi hai)
    target_freq = (2.4, 2.5)
    target_gain = 9.0

    print("Design optimize ho raha hai...")
    geometry, gain, s11, cost = optimize_design(
        target_freq_ghz=target_freq, target_gain_min=target_gain
    )

    freqs = np.linspace(cfg.FREQ_START, cfg.FREQ_END, cfg.N_S11_POINTS)

    plt.figure(figsize=(9, 5))
    plt.plot(freqs, s11, "b-", linewidth=2, label="Predicted S11")

    # -10 dB reference line -- iske neeche wala region "acceptable match" hota hai
    plt.axhline(y=-10, color="gray", linestyle="--", label="-10 dB threshold")

    # Target band ko highlight karo (halka green shade)
    plt.axvspan(target_freq[0], target_freq[1], color="green", alpha=0.15,
                label=f"Target Band ({target_freq[0]}-{target_freq[1]} GHz)")

    plt.xlabel("Frequency (GHz)")
    plt.ylabel("S11 (dB)")
    plt.title(f"Optimized Design | Predicted Gain: {gain:.2f} dBi | Cost: {cost:.4f}")
    plt.legend()
    plt.grid(alpha=0.3)

    out_path = f"{cfg.PLOTS_DIR}/optimized_design_s11.png"
    plt.savefig(out_path, dpi=150)
    plt.close()

    print(f"\nGraph saved to: {out_path}")
    print("\n===== Geometry Parameters =====")
    for name, val in zip(cfg.PARAM_NAMES, geometry):
        print(f"  {name}: {val:.3f} mm")

    # ---------------- Simple interpretation guide ----------------
    band_mask = (freqs >= target_freq[0]) & (freqs <= target_freq[1])
    band_s11 = s11[band_mask]
    below_minus10 = np.all(band_s11 <= -10)

    print("\n===== Interpretation =====")
    if below_minus10:
        print("Target band ke andar S11 pura -10 dB se neeche hai -> GOOD MATCH.")
    else:
        print("WARNING: Target band ke kuch hisson mein S11 -10 dB se upar hai")
        print("-> is band mein antenna utna acha kaam nahi karega. Target ya")
        print("   geometry bounds adjust karke dubara try karo.")

    if gain >= target_gain:
        print(f"Predicted gain ({gain:.2f} dBi) target ({target_gain} dBi) se match/zyada hai -> GOOD.")
    else:
        print(f"WARNING: Predicted gain ({gain:.2f} dBi) target ({target_gain} dBi) se kam hai.")


if __name__ == "__main__":
    main()
