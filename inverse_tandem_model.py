"""
inverse_tandem_model.py
------------------------
YEH FILE PAPER SE SABSE BADA UPGRADE HAI.

Paper mein "inverse design" ka matlab tha: 2 million geometry
combinations try karo, forward model se unka gain/S11 predict karo,
fir jo achha nikle usko filter kar lo. Yeh slow hai aur "inverse"
naam ke layak nahi (kyunki koi network directly inverse nahi seekh raha).

Hum yahan ek REAL inverse network banayenge jo seedha yeh seekhega:
    target spec (gain + S11 curve) --> geometry parameters

PROBLEM: Ek hi target spec ko multiple geometries satisfy kar sakti
hain (non-unique/ill-posed problem) -- agar hum seedha
(spec -> geometry) supervised training karein, to network confuse ho
jayega kyunki same input ke multiple "correct" outputs hain, aur
network unka average seekh lega (jo galat hoga).

SOLUTION -- Tandem Network (Liu et al. 2018 ka standard trick):
    1. Pehle forward model train karo (geometry -> spec) [already done]
    2. Forward model ke weights FREEZE kar do (usme aur training na ho)
    3. Ek naya inverse network banao: spec -> geometry
    4. Inverse network ke output (predicted geometry) ko FROZEN forward
       model mein pass karo -> yeh predicted spec dega
    5. Loss = (predicted spec) vs (original target spec)
       -- geometry par direct loss NAHI lagate, spec par lagate hain!

Isse inverse network koi bhi VALID geometry seekh sakta hai jo target
spec ko satisfy kare -- chahe woh training data ki exact geometry na ho.
Yeh non-uniqueness problem ko elegantly solve karta hai.
"""

from tensorflow import keras
from tensorflow.keras import layers
import config as cfg


def build_inverse_network():
    """
    Sirf inverse part: spec (402) -> geometry (6, normalized 0-1)
    Output par sigmoid lagaya hai kyunki geometry bhi 0-1 normalized hai.
    """
    inputs = keras.Input(shape=(cfg.N_S11_POINTS + 1,), name="target_spec_input")

    x = layers.Dense(256)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(64)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)

    x = layers.Dense(32)(x)
    x = layers.LeakyReLU(alpha=0.1)(x)

    outputs = layers.Dense(cfg.N_PARAMS, activation="sigmoid", name="geometry_output")(x)

    return keras.Model(inputs, outputs, name="inverse_network")


def build_tandem_model(forward_model, inverse_network):
    """
    Tandem model = inverse_network -> (frozen) forward_model
    Training ke time sirf inverse_network ke weights update honge.
    """
    # Forward model ko FREEZE karna zaroori hai -- warna gradient
    # forward model ko bhi badal dega aur poora surrogate hi bigad jayega.
    forward_model.trainable = False

    spec_input = keras.Input(shape=(cfg.N_S11_POINTS + 1,), name="target_spec_input")
    predicted_geometry = inverse_network(spec_input)
    predicted_spec = forward_model(predicted_geometry)

    tandem = keras.Model(spec_input, predicted_spec, name="tandem_model")
    tandem.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4), loss="mse", metrics=["mae"])
    return tandem
