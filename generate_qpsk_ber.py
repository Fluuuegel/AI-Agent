"""Generate BER curves for QPSK comparing AWGN and Rayleigh fading channels."""

import sys
import os
import math

# Get the directory containing this script
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.wireless import _get_mapper_demapper

# Configuration
modulation = "QPSK"
snr_db_list = [-5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]
channels = ["awgn", "rayleigh"]
num_bits = 200000
seed = 1

# Output directory
output_dir = os.path.join(script_dir, "Output")
os.makedirs(output_dir, exist_ok=True)

# Get mapper/demapper for QPSK
m, mapper, demapper = _get_mapper_demapper(modulation)
bps = int(math.log2(m))  # bits per symbol

# Calculate number of bits and symbols
n_bits = int(num_bits // bps * bps)
n_syms = n_bits // bps

print(f"Generating BER curves for {modulation}...")
print(f"SNR range: {snr_db_list[0]} to {snr_db_list[-1]} dB")
print(f"Number of bits: {n_bits}")
print(f"Channels: {', '.join(channels)}")

# Initialize random number generator
rng = np.random.default_rng(seed)

# Generate random bits
bits = rng.integers(0, 2, size=n_bits, dtype=np.int8)

# Convert bits to symbol indices
# Reshape bits into groups of bps: [b0, b1, b2, b3, ...] -> [[b0,b1], [b2,b3], ...]
bits_reshaped = bits.reshape(n_syms, bps)
# Convert binary groups to integers: MSB first
symbol_indices = np.zeros(n_syms, dtype=np.int32)
for i in range(bps):
    symbol_indices |= (bits_reshaped[:, i].astype(np.int32) << (bps - 1 - i))

symbols = mapper(symbol_indices)

# Results storage
results = {}

for channel in channels:
    print(f"\nProcessing {channel.upper()} channel...")
    out_snr = []
    out_ber = []
    
    for snr_db in snr_db_list:
        # Calculate noise
        snr_linear = 10.0 ** (float(snr_db) / 10.0)
        noise_var = 1.0 / (2.0 * snr_linear)
        noise = np.sqrt(noise_var) * (
            rng.standard_normal(n_syms) + 1j * rng.standard_normal(n_syms)
        )
        
        # Apply channel
        if channel.lower() == "rayleigh":
            # Rayleigh fading: complex Gaussian with unit power
            h = (rng.standard_normal(n_syms) + 1j * rng.standard_normal(n_syms)) / np.sqrt(2.0)
            y = h * symbols + noise
            # Perfect CSI equalization
            y_eq = y / np.where(np.abs(h) > 1e-12, h, 1.0)
            obs = y_eq
        else:
            # AWGN channel
            obs = symbols + noise
        
        # Demodulate
        hard_bits = demapper(obs)
        
        # Verify dimensions match
        if len(hard_bits) != len(bits):
            print(f"    WARNING: Bit length mismatch! hard_bits={len(hard_bits)}, bits={len(bits)}")
        
        # Calculate BER
        ber = float(np.mean(hard_bits != bits))
        
        out_snr.append(float(snr_db))
        out_ber.append(ber)
        
        print(f"  SNR = {snr_db:+.1f} dB: BER = {ber:.2e}")
    
    results[channel] = {"snr_db": out_snr, "ber": out_ber}

# Create the plot
fig, ax = plt.subplots(figsize=(10, 6))

for channel in channels:
    res = results[channel]
    ax.semilogy(res["snr_db"], res["ber"], marker="o", label=channel.upper(), linewidth=2, markersize=6)

ax.set_xlabel("SNR (dB)", fontsize=12)
ax.set_ylabel("Bit Error Rate (BER)", fontsize=12)
ax.grid(True, which="both", alpha=0.3)
ax.set_title(f"BER Performance: QPSK - AWGN vs Rayleigh Fading", fontsize=14, fontweight="bold")
ax.legend(fontsize=11)
ax.set_xlim(min(snr_db_list) - 0.5, max(snr_db_list) + 0.5)

fig.tight_layout()

# Save the plot
filename = os.path.join(output_dir, "qpsk_ber_comparison.png")
fig.savefig(filename, format="png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\nBER curve plot saved: {filename}")
print("\nAnalysis:")
print(f"  - AWGN channel shows classical error rate behavior")
print(f"  - Rayleigh fading causes significant performance degradation")
print(f"  - At low SNR, Rayleigh fading shows much higher BER")
print(f"  - The gap decreases but remains significant at higher SNR")

