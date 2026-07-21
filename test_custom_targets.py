from design_optimizer import optimize_design

def main():
    print("--- Running Try 1: WiFi 5GHz band ---")
    g1, gain1, s11_1, cost1 = optimize_design(target_freq_ghz=(5.15, 5.35), target_gain_min=8.0)
    print(f"5GHz Design Gain: {gain1:.2f} dBi, Cost: {cost1:.4f}")

    print("\n--- Running Try 2: 2.4GHz High Gain ---")
    g2, gain2, s11_2, cost2 = optimize_design(target_freq_ghz=(2.4, 2.5), target_gain_min=9.8)
    print(f"2.4GHz Design Gain: {gain2:.2f} dBi, Cost: {cost2:.4f}")

if __name__ == '__main__':
    main()
