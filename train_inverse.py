"""
train_inverse.py
------------------
Yeh script tandem network train karta hai. Forward model pehle se
trained hona chahiye (train_forward.py pehle chalayein).

Run: python train_inverse.py
"""

from tensorflow import keras
import config as cfg
from data_utils import prepare_forward_dataset
from inverse_tandem_model import build_inverse_network, build_tandem_model


def main():
    print("Pretrained forward model load ho raha hai...")
    # compile=False -- kyunki humne custom weighted loss use kiya tha train_forward.py
    # mein, aur yahan forward_model sirf PREDICT karne ke liye chahiye (frozen rahega,
    # tandem model mein), isliye uski original loss/optimizer wapas load karne ki
    # zaroorat nahi hai.
    forward_model = keras.models.load_model(cfg.FORWARD_MODEL_PATH, compile=False)

    # Training data reuse kar rahe hain -- ab "input" target spec hai
    # aur "output" bhi wahi spec hai (kyunki tandem ka loss spec-vs-spec hai)
    X_geom, y_spec, X_geom_test, y_spec_test = prepare_forward_dataset()

    inverse_net = build_inverse_network()
    tandem = build_tandem_model(forward_model, inverse_net)
    tandem.summary()

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=30, restore_best_weights=True, verbose=1
    )
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=15, min_lr=1e-6, verbose=1
    )

    # NOTE: Tandem model ka INPUT bhi spec hai aur TARGET bhi spec hai
    # (y_spec dono jagah use ho raha hai) -- geometry beech mein
    # sirf ek intermediate latent step ki tarah use ho rahi hai.
    history = tandem.fit(
        y_spec, y_spec,
        validation_split=cfg.VAL_SPLIT,
        batch_size=cfg.BATCH_SIZE,
        epochs=cfg.EPOCHS_INVERSE,
        callbacks=[early_stop, reduce_lr],
        verbose=2,
    )

    # Sirf inverse_net save karenge (yehi asli deliverable hai)
    inverse_net.save(cfg.INVERSE_MODEL_PATH)
    print(f"\nInverse network saved to: {cfg.INVERSE_MODEL_PATH}")

    # Quick sanity check: test set ke spec dekar geometry predict karo,
    # fir usko forward model mein daal kar dekho spec wapas match hoti hai kya
    test_loss, test_mae = tandem.evaluate(y_spec_test, y_spec_test, verbose=0)
    print(f"Tandem Test Loss (MSE): {test_loss:.5f} | Test MAE: {test_mae:.5f}")


if __name__ == "__main__":
    main()
