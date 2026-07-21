"""
train_forward.py
------------------
Isse run karke forward surrogate model actually TRAIN hota hai
(original paper ke code mein .fit() line comment out thi -- unhone
sirf pretrained weights load kiye the, actual training show nahi ki thi!)

Run: python train_forward.py
"""

import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras

import config as cfg
from data_utils import prepare_forward_dataset, denormalize_gain, denormalize_s11
from forward_model import build_forward_model


def main():
    print("Data load ho raha hai...")
    X_train, y_train, X_test, y_test = prepare_forward_dataset()
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

    model = build_forward_model()
    model.summary()

    # EarlyStopping -> jab validation loss improve hona band ho jaye, training rok do
    # (isse overfitting bhi rukta hai aur time bhi bachta hai)
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=30, restore_best_weights=True, verbose=1
    )
    # ReduceLROnPlateau -> agar loss stuck ho jaye to learning rate chhota kar do
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=15, min_lr=1e-6, verbose=1
    )
    checkpoint = keras.callbacks.ModelCheckpoint(
        cfg.FORWARD_MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=0
    )

    history = model.fit(
        X_train, y_train,
        validation_split=cfg.VAL_SPLIT,
        batch_size=cfg.BATCH_SIZE,
        epochs=cfg.EPOCHS_FORWARD,
        callbacks=[early_stop, reduce_lr, checkpoint],
        verbose=2,
    )

    # ---------------- Training curve plot ----------------
    plt.figure()
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Forward Model Training Curve")
    plt.legend()
    plt.savefig(f"{cfg.PLOTS_DIR}/forward_training_curve.png")
    plt.close()

    # ---------------- Test set evaluation ----------------
    pred = model.predict(X_test)
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss (MSE): {test_loss:.5f} | Test MAE: {test_mae:.5f}")

    # Actual units mein convert karke kuch sample plots banate hain (sanity check)
    true_gain = denormalize_gain(y_test[:, 0])
    pred_gain = denormalize_gain(pred[:, 0])
    true_s11 = denormalize_s11(y_test[:, 1:].copy())
    pred_s11 = denormalize_s11(pred[:, 1:].copy())

    freqs = np.linspace(cfg.FREQ_START, cfg.FREQ_END, cfg.N_S11_POINTS)
    for i in np.random.choice(len(X_test), size=min(3, len(X_test)), replace=False):
        plt.figure()
        plt.plot(freqs, true_s11[i], "k", label="True S11")
        plt.plot(freqs, pred_s11[i], "r--", label="Predicted S11")
        plt.xlabel("Frequency (GHz)")
        plt.ylabel("S11 (dB)")
        plt.title(f"Test Sample {i} | True Gain={true_gain[i]:.2f} Pred Gain={pred_gain[i]:.2f}")
        plt.legend()
        plt.savefig(f"{cfg.PLOTS_DIR}/forward_test_sample_{i}.png")
        plt.close()

    print(f"\nModel saved to: {cfg.FORWARD_MODEL_PATH}")
    print(f"Plots saved to: {cfg.PLOTS_DIR}/")


if __name__ == "__main__":
    main()
