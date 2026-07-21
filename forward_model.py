"""
forward_model.py
-----------------
Yeh humara IMPROVED forward surrogate model hai:
geometry (6 params) -> gain + S11 curve (402 outputs)

Paper ke plain MLP se improvements:
1. BatchNormalization -> training stable aur fast hoti hai
2. Dropout -> overfitting kam karta hai (paper mein bilkul nahi tha)
3. LeakyReLU -> "dying ReLU" problem avoid karta hai
4. Thoda chhota aur efficient network (paper ka 512-neuron wala layer
   overkill tha itne chhote dataset ke liye -> overfitting risk)
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import config as cfg


def weighted_s11_loss(alpha=cfg.WEIGHTED_LOSS_ALPHA):
    """
    NAYA CUSTOM LOSS -- deep null (sharp dip) ko extra weight deta hai.

    Problem: plain MSE har frequency point ko barabar treat karta hai,
    isliye deep, narrow null (jisme sirf 3-4 points hote hain 401 mein
    se) ko model ignore-jaisa kar deta hai aur uski depth kam predict
    karta hai (jaisa humne test plots mein dekha -- true -40dB, pred -23dB).

    Fix: S11 curve mein jitna deeper point (matlab normalized value
    jitna zyada, kyunki humne S11 ko invert karke normalize kiya tha),
    usko utna zyada weight do loss calculate karte waqt. Isse model
    deep null ko "important" samjhega aur usse zyada seekhne ki
    koshish karega.

    y_true[:, 0] = gain (isko weight nahi dena, sirf S11 columns ko)
    y_true[:, 1:] = S11 curve (401 points)
    """
    def loss_fn(y_true, y_pred):
        gain_true, gain_pred = y_true[:, 0:1], y_pred[:, 0:1]
        s11_true, s11_pred = y_true[:, 1:], y_pred[:, 1:]

        gain_loss = tf.reduce_mean(tf.square(gain_true - gain_pred))

        # weight = 1 (normal points) se lekar (1 + alpha) tak (sabse deep null point)
        # kyunki s11_true already 0-1 normalized hai (0 = shallow, 1 = sabse deep null)
        weights = 1.0 + alpha * s11_true
        s11_loss = tf.reduce_mean(weights * tf.square(s11_true - s11_pred))

        return gain_loss + s11_loss

    return loss_fn


def build_forward_model(use_weighted_loss=True):
    inputs = keras.Input(shape=(cfg.N_PARAMS,), name="geometry_input")

    x = layers.Dense(32)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(0.1)(x)

    x = layers.Dense(64)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(0.1)(x)

    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(0.15)(x)

    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(0.15)(x)

    # Output: 1 gain + 401 S11 points = 402, sigmoid kyunki sab 0-1 normalized hai
    outputs = layers.Dense(cfg.N_S11_POINTS + 1, activation="sigmoid", name="gain_s11_output")(x)

    model = keras.Model(inputs, outputs, name="forward_surrogate")

    # use_weighted_loss=True -> naya loss jo deep null ko extra weight deta hai
    # use_weighted_loss=False -> purana plain MSE (comparison ke liye rakha hai)
    loss = weighted_s11_loss() if use_weighted_loss else "mse"
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss=loss, metrics=["mae"])
    return model
