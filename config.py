"""
config.py
---------
Yeh file saari settings ek jagah rakhti hai — paths, hyperparameters,
normalization bounds, waghera. Purane code mein yeh sab train.py aur
predict.py mein hardcoded the (bura practice), isliye hum inhe alag
kar rahe hain taaki future mein sirf yeh ek file edit karni pade.
"""

import os

# ---------------- Paths ----------------
DATA_PATH = "train_data.txt"          # original dataset (6 params + gain + 401 S11 points)
FORWARD_MODEL_PATH = "forward_model.h5"
INVERSE_MODEL_PATH = "inverse_model.h5"
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ---------------- Data shape ----------------
N_PARAMS = 6        # h, Scale_X, Scale_Y, Offset_y, Scale_Slot, Uw3
N_S11_POINTS = 401  # 1.5 GHz se 3.5 GHz tak, 401 sample points
FREQ_START = 1.5
FREQ_END = 3.5

# ---------------- Normalization bounds (geometry) ----------------
# Yeh woh min/max hain jinke andar humara design space hai.
# [min, max] har parameter ke liye — original paper wale hi rakhe hain.
PARAM_BOUNDS = {
    "h":            (6 - 1, 9 + 1),
    "Scale_X":      (70 - 1, 80 + 1),
    "Scale_Y":      (38 - 1, 44 + 1),
    "Offset_y":     (-7 - 1, -5 + 1),
    "Scale_Slot":   (9 - 1, 12 + 1),
    "Uw3":          (10 - 1, 12 + 1),
}
PARAM_NAMES = list(PARAM_BOUNDS.keys())

# ---------------- Normalization bounds (outputs) ----------------
GAIN_MIN, GAIN_MAX = 5, 10   # dBi
S11_MIN, S11_MAX = 0, 70     # (already inverted+clipped so it's positive)

# ---------------- Training hyperparameters ----------------
TRAIN_SPLIT = 0.8     # 80% train, baaki test/val ke liye
VAL_SPLIT = 0.15       # is 80% ka 15% validation ke liye (Keras ke andar)
BATCH_SIZE = 64
EPOCHS_FORWARD = 500   # EarlyStopping lagega, isliye zyada rakhna safe hai
EPOCHS_INVERSE = 500
RANDOM_SEED = 42

# Deep-null weighted loss ka strength -- jitna zyada, utna zyada deep null
# par focus hoga training ke time. 5.0 se start karo, agar depth abhi bhi
# kam lage to 10.0 try karna, agar overall curve kharab lage to 2.0 try karna.
WEIGHTED_LOSS_ALPHA = 10.0
