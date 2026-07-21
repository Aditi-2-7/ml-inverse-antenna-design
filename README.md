# Improved Patch Antenna Inverse Design

A deep-learning forward–inverse framework for designing low-profile, wideband U-slot microstrip patch antennas — built on the dataset and design philosophy introduced in:

> X. You and F. H. Lin, "Energy Efficient Design of Low-Profile Wideband Microstrip Patch Antennas Using Deep Learning," *2023 IEEE International Conference on Microwave and Millimeter Wave Technology (ICMMT)*. DOI: [10.1109/ICMMT58241.2023.10276793](https://doi.org/10.1109/ICMMT58241.2023.10276793)

## How Is This Better Than the Original Paper?

| Aspect | Original Paper | This Improved Version |
|---|---|---|
| Forward model | Plain MLP, no Dropout/BatchNorm | BatchNorm + Dropout + LeakyReLU on every layer (reduces overfitting) |
| Training | Training loop not clearly demonstrated in the released code | Full training loop with EarlyStopping + ReduceLROnPlateau + checkpointing |
| "Inverse design" | Brute-force lookup: 4 million forward-model predictions searched for a nearest match | A real learned inverse network (Tandem architecture) — maps target spec directly to geometry |
| Design optimization | Fixed, pre-computed grid, discrete steps | `differential_evolution` (evolutionary optimization) — continuous parameter space, converges in seconds |
| Custom targets | Only demonstrated for 3 predefined bands | Any (frequency band, minimum gain) pair can be specified directly in `design_optimizer.py` |
| Code structure | Not published / monolithic | Modular: separate files for config, data, model, training, and optimization |

## Project Structure

```
config.py                  # paths, hyperparameters, normalization bounds
data_utils.py               # data loading, normalization, train/test split
forward_model.py             # forward surrogate network (geometry -> gain + S11)
inverse_tandem_model.py       # tandem inverse network (spec -> geometry)
design_optimizer.py           # differential-evolution based design search
train_forward.py             # trains the forward surrogate model
train_inverse.py              # trains the tandem inverse network
evaluate_test_sample.py        # forward-model accuracy check on a test sample
visualize_design.py            # plots an optimized design's S11 spectrum
test_multiple_targets.py        # runs the optimizer against several targets at once
main.py                        # single entry point (train / design)
```

## Setup

1. **Open the project folder** in VS Code (`File > Open Folder`).

2. **Install the Python extension** (if not already installed): open the Extensions panel (four-squares icon) in the VS Code sidebar, search "Python" (Microsoft), and install it.

3. **Create a virtual environment** — open a terminal inside VS Code (`` Ctrl+` `` or `Terminal > New Terminal`):
   ```bash
   python -m venv venv
   ```
   Activate it:
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`

4. **Point VS Code to the right interpreter**: press `Ctrl+Shift+P`, search "Python: Select Interpreter", and choose the `venv` one (usually shown as `./venv/bin/python` or `.\venv\Scripts\python.exe`).

5. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   This may take a while since TensorFlow is a large package.

6. GPU support (optional, NVIDIA cards only): install CUDA/cuDNN separately following TensorFlow's official GPU setup guide. CPU-only also works, just slower.

## Running the Pipeline

```bash
# Step A: Train the forward surrogate model (geometry -> gain + S11)
python train_forward.py
```
This produces `forward_model.h5`, along with a training-curve plot and a few sample S11 comparison plots under `plots/`.

```bash
# Step B: Train the inverse (tandem) network (target spec -> geometry)
python train_inverse.py
```
This produces `inverse_model.h5`.

Or run both together:
```bash
python main.py train
```

```bash
# Step C: Optimize a custom design
python main.py design
```
This prints the best geometry parameters found for the target specified inside `main.py`'s `design()` function (default: 2.4–2.5 GHz band, gain ≥ 9 dBi — editable directly in the code).

**Shortcut in VS Code:** open a file, click the "Run Python File" (▷) button in the top-right corner, or press `F5` (the first time, it will ask you to select a debug configuration — choose "Python File").

## Specifying a Custom Target

Inside `main.py`, the `design()` function looks like this:
```python
geometry, gain, s11, cost = optimize_design(
    target_freq_ghz=(2.4, 2.5),   # set your target band here
    target_gain_min=9.0,           # set your target gain here
)
```
Edit these two values to target any frequency band (e.g., `(5.1, 5.8)` for 5 GHz Wi-Fi) or gain requirement — no other hardcoding is needed.

## Results

**Forward model accuracy (692 held-out test samples, 20% of the dataset):**

| Metric | Value |
|---|---|
| Gain — Mean Absolute Error | 0.022 dBi |
| Gain — RMSE | 0.028 dBi |
| S11 — Mean Absolute Error | 0.618 dB |
| S11 — RMSE | 1.209 dB |

**Multi-target optimization results:**

| Target | Predicted Gain (dBi) | Optimizer Cost | Geometry (h, Scale_X, Scale_Y, Offset_y, Scale_Slot, Uw3) |
|---|---|---|---|
| 2.4–2.5 GHz (Standard, gain ≥ 9.0) | 9.07 | 0.0000 | 8.95, 74.05, 40.29, -6.95, 9.87, 10.49 |
| 1.8–2.0 GHz (Lower band, gain ≥ 8.5) | 8.69 | 357.23 | 8.03, 69.00, 43.49, -8.00, 11.71, 12.96 |
| 2.4–2.5 GHz (Tough gain, gain ≥ 9.8) | 9.62 | 1.7611 | 5.39, 80.99, 43.44, -6.54, 8.72, 9.02 |

The high cost on the 1.8–2.0 GHz target is a genuine, honest finding: the underlying training data (like the reference paper's) is built around a 2.4 GHz-band design, so no geometry in the trained design space can satisfy a lower-band target — and the cost function correctly reports that instead of returning a false positive.

## Future Scope

1. **Generate more training data** — write CST/HFSS automation scripts to produce more samples in this 6-parameter design space (the reference paper used only 3,456 samples — 10,000+ would likely improve accuracy).
2. **Try a 1D CNN** for predicting the S11 curve instead of dense layers — since S11 is a smooth curve, a CNN may capture its patterns more efficiently.
3. **Multi-topology support** — currently only the U-slot patch is supported; adding other slot shapes (E-shape, H-shape) plus a "topology type" input would let a single model design multiple antenna types.
4. **Uncertainty estimation** — using MC-Dropout or an ensemble to also predict confidence, so that "risky" designs can be flagged for real-simulation verification.
5. **Full-wave simulation validation** — verify at least the top few optimized designs in CST/HFSS to confirm the model's predictions match real electromagnetic behavior, a necessary step for any surrogate-model based design pipeline.

## Reference

X. You and F. H. Lin, "Energy Efficient Design of Low-Profile Wideband Microstrip Patch Antennas Using Deep Learning," 2023 IEEE ICMMT. DOI: 10.1109/ICMMT58241.2023.10276793
