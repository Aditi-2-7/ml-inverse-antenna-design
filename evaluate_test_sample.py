"""
evaluate_test_sample.py
-------------------------
Yeh ek test sample lekar model ki accuracy dikhata hai:
- Left: True vs Predicted S11 curve
- Right: True vs Predicted Gain (bar chart)

FIX kiya gaya bugs (pehle wali custom script mein the):
1. Geometry ko model mein daalne se pehle NORMALIZE karna zaroori hai
   (data_utils.normalize_geometry use kiya)
2. Column indexing sahi ki: y ka column 0 = gain, columns 1: = S11
   (pehle galti se gain aur S11 mix ho rahe the)
3. Frequency range sahi ki: 1.5-3.5 GHz (config.py se), 2.0-6.0 nahi
4. Model ka output bhi normalized (0-1) hota hai -- ise wapas asli
   units (dBi, dB) mein convert karna zaroori hai (denormalize_gain,
   denormalize_s11 use kiya)
"""

import numpy as np
import matplotlib.pyplot as plt
import keras

import config as cfg
from data_utils import (
    load_raw_data, split_features, normalize_geometry,
    denormalize_gain, denormalize_s11,
)


def main(sample_idx=0):
    data = load_raw_data()
    geometry, gain, s11 = split_features(data)

    # Same train/test split jo train_forward.py mein use hua tha
    n_total = len(data)
    n_train = int(cfg.TRAIN_SPLIT * n_total)

    geometry_test = geometry[n_train:]
    gain_test = gain[n_train:]
    s11_test = s11[n_train:]

    model = keras.models.load_model(cfg.FORWARD_MODEL_PATH, compile=False)

    # ---- FIX 1: geometry ko normalize karo model mein dene se pehle ----
    x_sample_raw = geometry_test[sample_idx:sample_idx + 1]
    x_sample_norm = normalize_geometry(x_sample_raw)

    pred_norm = model.predict(x_sample_norm, verbose=0)[0]  # shape (402,)

    # ---- FIX 2 & 4: sahi column split + denormalize ----
    gain_pred = denormalize_gain(pred_norm[0])
    s11_pred = denormalize_s11(pred_norm[1:].copy())

    gain_true = gain_test[sample_idx]
    s11_true = s11_test[sample_idx]

    # ---- FIX 3: sahi frequency range ----
    freqs = np.linspace(cfg.FREQ_START, cfg.FREQ_END, cfg.N_S11_POINTS)

    plt.figure(figsize=(10, 4.5))

    # ---- S11 Spectrum Plot ----
    plt.subplot(1, 2, 1)
    plt.plot(freqs, s11_true, "k-", linewidth=2, label="True S11")
    plt.plot(freqs, s11_pred, "r--", linewidth=2, label="Predicted S11")
    plt.axhline(-10, color="blue", linestyle=":", label="-10 dB Threshold")
    plt.title(f"S11 Spectrum (Test Sample {sample_idx})")
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("S11 (dB)")
    plt.grid(True)
    plt.legend()

    # ---- Peak Gain Bar Chart ----
    plt.subplot(1, 2, 2)
    bars = plt.bar(["True Gain", "Predicted Gain"], [gain_true, gain_pred],
                    color=["black", "crimson"], width=0.4)
    plt.ylabel("Gain (dBi)")
    plt.title("Peak Gain Evaluation")

    min_val = min(gain_true, gain_pred, 0) - 1.0
    max_val = max(gain_true, gain_pred, 0) + 1.0
    plt.ylim(min_val, max_val)
    plt.grid(axis="y")

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.05,
                  f"{yval:.2f} dBi", ha="center", va="bottom")

    plt.tight_layout()
    out_path = f"{cfg.PLOTS_DIR}/eval_test_sample_{sample_idx}.png"
    plt.savefig(out_path)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main(sample_idx=300)
