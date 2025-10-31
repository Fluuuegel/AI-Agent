Wireless Simulation MCP Server (FastMCP)

This server exposes wireless simulation tools via MCP. Tools prefer Nvidia Sionna/TensorFlow when available and fall back to NumPy. Plotting returns base64 PNG images.

Tools
- free_space_link: Free-space path loss and received power
- ideal_constellation: Ideal I/Q points for BPSK/QPSK/16QAM/64QAM
- simulate_constellation: Noisy constellation samples (arrays of i/q)
- ber_curve: BER estimates over SNR list
- plot_constellation: Constellation diagrams as base64 PNGs
- plot_ber: BER curves as base64 PNG

Setup
1. Install deps
  pip install -r "AI Agent/requirements.txt"

2. (Optional) Install Sionna + TensorFlow for Sionna-backed constellations
  pip install tensorflow sionna

3. Cursor MCP configuration in .cursor/mcp.json

  ```
  {
    "mcpServers": {
      "wireless-sionna-tools": {
        "command": "D:\\KTH\\DD2430\\Sionna\\sionna\\.venv\\Scripts\\python.exe",
        "args": ["D:\\KTH\\DD2430\\AI Agent\\server.py"],
        "env": {
          "PYTHONUTF8": "1"
        }
      }
    }
  }
  Restart Cursor to load the server.
  ```

Example calls
- 64QAM constellation plots at -5 and 15 dB (AWGN)
{ "tool": "plot_constellation", "params": {"modulation": "64QAM", "snr_db_list": [-5, 15], "channel": "awgn", "num_symbols": 2000 } }

- QPSK BER (AWGN vs Rayleigh)
{ "tool": "plot_ber", "params": {"modulation": "QPSK", "snr_db_list": [-5, 0, 5, 10, 15], "channels": ["awgn", "rayleigh"], "num_bits": 100000 } }

- Raw constellation samples
{ "tool": "simulate_constellation", "params": {"modulation": "16QAM", "snr_db": 10, "channel": "awgn", "num_symbols": 3000 } }

Returned images are base64-encoded PNGs; decode to view or save.







