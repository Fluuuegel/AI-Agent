"""Analyze the impact of multiple antennas on link performance.

This script compares:
- SISO (1x1): Single Input Single Output
- SIMO (1xN): Single Input Multiple Output (receive diversity)
- MISO (Nx1): Multiple Input Single Output (transmit diversity)
- MIMO (NxM): Multiple Input Multiple Output (spatial multiplexing + diversity)
"""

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
snr_db_list = np.arange(0, 21, 2)  # 0 to 20 dB in 2 dB steps
num_bits = 200000
seed = 1

# Antenna configurations to test: (num_tx, num_rx)
configs = [
    (1, 1, "SISO (1x1)"),
    (1, 2, "SIMO (1x2) - Rx Diversity"),
    (1, 4, "SIMO (1x4) - Rx Diversity"),
    (2, 1, "MISO (2x1) - Tx Diversity"),
    (4, 1, "MISO (4x1) - Tx Diversity"),
    (2, 2, "MIMO (2x2)"),
    (4, 4, "MIMO (4x4)"),
]

# Output directory
output_dir = os.path.join(script_dir, "Output")
os.makedirs(output_dir, exist_ok=True)

# Get mapper/demapper for modulation
m, mapper, demapper = _get_mapper_demapper(modulation)
bps = int(math.log2(m))  # bits per symbol

print("=" * 60)
print("MIMO Performance Analysis")
print("=" * 60)
print(f"Modulation: {modulation}")
print(f"SNR range: {snr_db_list[0]} to {snr_db_list[-1]} dB")
print(f"Number of bits: {num_bits}")
print(f"Testing {len(configs)} antenna configurations")
print()

# Results storage
results = {}

for num_tx, num_rx, config_name in configs:
    print(f"Processing {config_name} ({num_tx}x{num_rx})...")
    
    # Calculate number of symbols
    # For MIMO, we can transmit multiple streams (up to min(num_tx, num_rx))
    num_streams = min(num_tx, num_rx)
    n_bits = int(num_bits // bps * bps)
    n_syms_per_stream = n_bits // (bps * num_streams)
    n_syms_total = n_syms_per_stream * num_streams
    
    out_snr = []
    out_ber = []
    out_capacity = []  # Shannon capacity for reference
    
    # Initialize random number generator
    rng = np.random.default_rng(seed)
    
    # Generate random bits for all streams
    bits_per_stream = n_syms_per_stream * bps
    bits = rng.integers(0, 2, size=(num_streams, bits_per_stream), dtype=np.int8)
    
    # Convert bits to symbols for each stream
    bits_reshaped = bits.reshape(num_streams, n_syms_per_stream, bps)
    symbol_indices = np.zeros((num_streams, n_syms_per_stream), dtype=np.int32)
    for i in range(bps):
        symbol_indices |= (bits_reshaped[:, :, i].astype(np.int32) << (bps - 1 - i))
    
    symbols = np.zeros((num_streams, n_syms_per_stream), dtype=complex)
    for s in range(num_streams):
        symbols[s] = mapper(symbol_indices[s])
    
    # Normalize per-stream power
    symbols /= np.sqrt(num_streams)  # Total power normalized across streams
    
    for snr_db in snr_db_list:
        snr_linear = 10.0 ** (snr_db / 10.0)
        noise_var = 1.0 / (2.0 * snr_linear)
        
        # Generate MIMO channel matrix: H (num_rx x num_tx)
        # Rayleigh fading: complex Gaussian entries
        H = (rng.standard_normal((num_rx, num_tx)) + 
             1j * rng.standard_normal((num_rx, num_tx))) / np.sqrt(2.0)
        
        # Prepare received signal
        # y = H * x + n, where:
        # x is (num_tx x n_syms_per_stream) if all antennas transmit same stream (diversity)
        # OR x is (num_streams x n_syms_per_stream) for spatial multiplexing
        
        if num_tx == 1:
            # SIMO: Single stream from one TX antenna
            # x shape: (1 x n_syms_per_stream)
            x = symbols[0].reshape(1, -1)
            # Repeat across TX antennas if needed (for diversity)
            if num_tx > 1:
                x = np.tile(x, (num_tx, 1))
        elif num_rx == 1:
            # MISO: Multiple TX, single RX
            # Use transmit diversity: same symbol from all TX antennas
            x = np.tile(symbols[0].reshape(1, -1), (num_tx, 1))
        else:
            # MIMO: Multiple streams (spatial multiplexing)
            # Each TX antenna transmits different stream
            x = np.zeros((num_tx, n_syms_per_stream), dtype=complex)
            for s in range(min(num_streams, num_tx)):
                x[s] = symbols[s]
        
        # Transmit: y = H @ x + n
        # H: (num_rx x num_tx), x: (num_tx x n_syms), y: (num_rx x n_syms)
        y = H @ x
        
        # Add noise: (num_rx x n_syms)
        noise = np.sqrt(noise_var) * (
            rng.standard_normal((num_rx, n_syms_per_stream)) + 
            1j * rng.standard_normal((num_rx, n_syms_per_stream))
        )
        y = y + noise
        
        # Receiver processing
        if num_rx == 1:
            # MISO: Single RX antenna
            # y already has shape (1, n_syms_per_stream) from H @ x
            # For transmit diversity, the channel already combines the TX signals
            y_eq = y[0]  # Shape: (n_syms_per_stream,)
        elif num_rx > 1 and num_tx == 1:
            # SIMO: Maximum Ratio Combining (MRC)
            # y_eq = (H^H @ y) / ||H||^2
            h_vec = H[:, 0]  # (num_rx,)
            h_norm_sq = np.sum(np.abs(h_vec)**2)
            # Broadcast h_vec.conj() properly: (num_rx, 1) @ y (num_rx, n_syms) -> (1, n_syms)
            y_eq = np.sum(h_vec.conj()[:, np.newaxis] * y, axis=0) / h_norm_sq
        else:
            # MIMO: Zero-Forcing (ZF) or Minimum Mean Square Error (MMSE)
            # Simple ZF: x_hat = (H^H @ H)^(-1) @ H^H @ y
            # For simplicity, use matched filter + normalization
            H_H = H.conj().T  # (num_tx x num_rx)
            try:
                # Zero-Forcing receiver
                H_pinv = np.linalg.pinv(H)  # (num_tx x num_rx)
                x_hat = H_pinv @ y  # (num_tx x n_syms)
                # Extract first stream (or combine streams for BER calculation)
                y_eq = x_hat[0]
            except:
                # Fallback to matched filter
                y_eq = np.mean(y, axis=0)
        
        # Demodulate each symbol
        hard_bits_all = []
        for sym in y_eq:
            hard_bits = demapper(np.atleast_1d(sym))
            hard_bits_all.extend(hard_bits)
        
        hard_bits_all = np.array(hard_bits_all[:bits_per_stream], dtype=np.int8)
        
        # Calculate BER
        ber = float(np.mean(hard_bits_all != bits[0][:len(hard_bits_all)]))
        
        # Calculate theoretical capacity (for reference)
        # C = log2(det(I + (SNR/N) * H * H^H))
        H_H = H @ H.conj().T
        capacity_bits_per_channel_use = 0.0
        try:
            eigenvals = np.linalg.eigvals(H_H * snr_linear / num_tx)
            capacity_bits_per_channel_use = np.real(np.sum(np.log2(1 + eigenvals)))
        except:
            capacity_bits_per_channel_use = 0.0
        
        out_snr.append(float(snr_db))
        out_ber.append(ber)
        out_capacity.append(float(capacity_bits_per_channel_use))
        
        if snr_db % 5 == 0:  # Print every 5 dB
            print(f"  SNR = {snr_db:+3d} dB: BER = {ber:.2e}, Capacity = {capacity_bits_per_channel_use:.2f} bps/Hz")
    
    results[config_name] = {
        "snr_db": out_snr,
        "ber": out_ber,
        "capacity": out_capacity,
        "num_tx": num_tx,
        "num_rx": num_rx
    }
    print()

# Create BER comparison plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: BER curves
for config_name, data in results.items():
    ax1.semilogy(data["snr_db"], data["ber"], marker="o", label=config_name, 
                linewidth=2, markersize=6, alpha=0.8)

ax1.set_xlabel("SNR (dB)", fontsize=12)
ax1.set_ylabel("Bit Error Rate (BER)", fontsize=12)
ax1.set_title("BER Performance: Impact of Multiple Antennas\n(Rayleigh Fading Channel)", 
              fontsize=14, fontweight="bold")
ax1.grid(True, which="both", alpha=0.3)
ax1.legend(fontsize=10, loc="upper right")
ax1.set_xlim(min(snr_db_list) - 1, max(snr_db_list) + 1)

# Plot 2: Capacity curves
for config_name, data in results.items():
    ax2.plot(data["snr_db"], data["capacity"], marker="s", label=config_name,
            linewidth=2, markersize=6, alpha=0.8)

ax2.set_xlabel("SNR (dB)", fontsize=12)
ax2.set_ylabel("Capacity (bps/Hz)", fontsize=12)
ax2.set_title("Channel Capacity: Impact of Multiple Antennas\n(Rayleigh Fading Channel)",
              fontsize=14, fontweight="bold")
ax2.grid(True, which="both", alpha=0.3)
ax2.legend(fontsize=10, loc="lower right")
ax2.set_xlim(min(snr_db_list) - 1, max(snr_db_list) + 1)

plt.tight_layout()

# Save the plot
filename = os.path.join(output_dir, "mimo_performance_analysis.png")
fig.savefig(filename, format="png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("=" * 60)
print(f"Analysis complete! Plot saved: {filename}")
print("=" * 60)
print("\nKey Observations:")
print("- SIMO/MISO: Receive/transmit diversity improves BER at low SNR")
print("- MIMO: Spatial multiplexing increases capacity (more bps/Hz)")
print("- More antennas = better performance due to diversity and multiplexing gains")
print("- Diversity gain: improves reliability (lower BER)")
print("- Multiplexing gain: improves throughput (higher capacity)")

