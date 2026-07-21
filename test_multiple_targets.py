import numpy as np
import matplotlib.pyplot as plt
import config as cfg
from design_optimizer import optimize_design

TARGETS = [
    {"name": "2.4-2.5 GHz (Standard)", "freq": (2.4, 2.5), "gain": 9.0},
    {"name": "1.8-2.0 GHz (Lower band)", "freq": (1.8, 2.0), "gain": 8.5},
    {"name": "2.4-2.5 GHz (Tough gain)", "freq": (2.4, 2.5), "gain": 9.8},
]

def main():
    freqs = np.linspace(cfg.FREQ_START, cfg.FREQ_END, cfg.N_S11_POINTS)
    results = []

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(6 * len(TARGETS), 5))

    for i, t in enumerate(TARGETS):
        print("Optimizing for: " + t['name'] + " ...")
        geometry, gain, s11, cost = optimize_design(
            target_freq_ghz=t['freq'], target_gain_min=t['gain']
        )
        results.append((t, geometry, gain, cost))

        ax = axes[i]
        ax.plot(freqs, s11, "b-", linewidth=2, label="Predicted S11")
        ax.axhline(y=-10, color="gray", linestyle="--")
        ax.axvspan(t['freq'][0], t['freq'][1], color="green", alpha=0.15)
        title_text = t['name'] + "\nGain=" + format(gain, ".2f") + " dBi | Cost=" + format(cost, ".4f")
        ax.set_title(title_text, fontsize=10)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("S11 (dB)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    out_path = cfg.PLOTS_DIR + "/multi_target_comparison.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print("Comparison graph saved to: " + out_path)

    print("=" * 90)
    header = "Target".ljust(30) + "Gain (dBi)".ljust(15) + "Cost".ljust(12) + "Geometry"
    print(header)
    print("=" * 90)
    for t, geometry, gain, cost in results:
        geom_str = ", ".join(format(v, ".2f") for v in geometry)
        row = t['name'].ljust(30) + format(gain, ".2f").ljust(15) + format(cost, ".4f").ljust(12) + geom_str
        print(row)
    print("=" * 90)

if __name__ == "__main__":
    main()
