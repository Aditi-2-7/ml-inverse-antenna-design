"""
data_utils.py
-------------
Data load karna, normalize/denormalize karna, aur train/val/test split
banana — sab is file mein. Original code mein yeh saari cheezein
train.py ke andar hi mixed thi, ab reusable functions hain jo forward
aur inverse dono model train karte waqt use honge.
"""

import numpy as np
import config as cfg


def load_raw_data(path=cfg.DATA_PATH):
    """train_data.txt se raw data load karta hai."""
    data = np.loadtxt(path)
    return data


def split_features(data):
    """
    Data ko 3 parts mein todta hai:
    - geometry params (6 columns)
    - gain (1 column)
    - S11 curve (401 columns)
    """
    geometry = data[:, :cfg.N_PARAMS]
    gain = data[:, cfg.N_PARAMS]
    s11 = data[:, cfg.N_PARAMS + 1:]
    return geometry, gain, s11


def normalize_geometry(geometry):
    """Geometry params ko 0-1 range mein le aata hai (min-max normalization)."""
    mins = np.array([cfg.PARAM_BOUNDS[p][0] for p in cfg.PARAM_NAMES])
    maxs = np.array([cfg.PARAM_BOUNDS[p][1] for p in cfg.PARAM_NAMES])
    return (geometry - mins) / (maxs - mins)


def denormalize_geometry(geometry_norm):
    """0-1 range se wapas actual geometry values (mm) mein convert karta hai."""
    mins = np.array([cfg.PARAM_BOUNDS[p][0] for p in cfg.PARAM_NAMES])
    maxs = np.array([cfg.PARAM_BOUNDS[p][1] for p in cfg.PARAM_NAMES])
    return geometry_norm * (maxs - mins) + mins


def normalize_gain(gain):
    return (gain - cfg.GAIN_MIN) / (cfg.GAIN_MAX - cfg.GAIN_MIN)


def denormalize_gain(gain_norm):
    return gain_norm * (cfg.GAIN_MAX - cfg.GAIN_MIN) + cfg.GAIN_MIN


def normalize_s11(s11):
    """
    S11 negative dB mein hoti hai (jitna negative, utna acha match).
    Hum use invert karke positive banate hain, negative clip karte hain,
    fir 0-1 range mein normalize karte hain — jaisa original paper mein tha.
    """
    s11_inv = -s11
    s11_inv[s11_inv < 0] = 0
    return s11_inv / cfg.S11_MAX


def denormalize_s11(s11_norm):
    return -(s11_norm * cfg.S11_MAX)


def prepare_forward_dataset(seed=cfg.RANDOM_SEED):
    """
    Forward model (geometry -> gain + S11) ke liye poora dataset
    prepare karta hai: shuffle, normalize, train/test split.
    """
    data = load_raw_data()
    rng = np.random.default_rng(seed)
    rng.shuffle(data)

    geometry, gain, s11 = split_features(data)

    geometry_n = normalize_geometry(geometry)
    gain_n = normalize_gain(gain).reshape(-1, 1)
    s11_n = normalize_s11(s11.copy())

    outputs = np.hstack((gain_n, s11_n))  # shape (N, 402): [gain, s11...]

    n_total = len(data)
    n_train = int(cfg.TRAIN_SPLIT * n_total)

    X_train, X_test = geometry_n[:n_train], geometry_n[n_train:]
    y_train, y_test = outputs[:n_train], outputs[n_train:]

    return X_train, y_train, X_test, y_test
