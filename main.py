"""
main.py
--------
Poora pipeline ek hi jagah se chalane ke liye.

Run:
    python main.py train      # forward + inverse dono model train karega
    python main.py design     # trained models use karke ek design optimize karega
"""

import sys


def train_all():
    print(">>> STEP 1: Forward surrogate model train ho raha hai...")
    import train_forward
    train_forward.main()

    print("\n>>> STEP 2: Inverse (tandem) network train ho raha hai...")
    import train_inverse
    train_inverse.main()

    print("\nDone! Ab 'python main.py design' chala kar design optimize karein.")


def design():
    from design_optimizer import optimize_design
    import config as cfg

    geometry, gain, s11, cost = optimize_design(
        target_freq_ghz=(2.4, 2.5),   # yahan apna target band daal sakte hain
        target_gain_min=9.0,           # yahan apna target gain daal sakte hain
    )

    print("\n===== Best Design Found =====")
    for name, val in zip(cfg.PARAM_NAMES, geometry):
        print(f"  {name}: {val:.3f} mm")
    print(f"  Predicted Gain: {gain:.3f} dBi")
    print(f"  Optimization Cost (0=perfect): {cost:.4f}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "design"):
        print("Usage: python main.py [train|design]")
        sys.exit(1)

    if sys.argv[1] == "train":
        train_all()
    else:
        design()
