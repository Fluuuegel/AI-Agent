from __future__ import annotations

import math
import io
import base64
from typing import Dict, List, Tuple, TYPE_CHECKING

import numpy as np

# Optional: Sionna/TensorFlow for constellation definitions (preferred when available)
try:  # pragma: no cover - optional dependency
    import tensorflow as _tf  # type: ignore
    from sionna.mapping import Constellation as _SionnaConstellation  # type: ignore
    _HAVE_SIONNA = True
except Exception:  # pragma: no cover - fallback
    _tf = None
    _SionnaConstellation = None
    _HAVE_SIONNA = False

# Matplotlib for plotting
try:  # pragma: no cover
    import matplotlib
    matplotlib.use("Agg")  # headless backend
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
except Exception:  # pragma: no cover
    plt = None
    _HAVE_MPL = False


if TYPE_CHECKING:  # pragma: no cover - for type checkers only
    from fastmcp import FastMCP  # type: ignore


def register(mcp: "FastMCP") -> None:
    """Register wireless simulation tools with the given FastMCP instance."""

    @mcp.tool()
    def free_space_link(
        tx_xyz: List[float] = (0.0, 0.0, 0.0),
        rx_xyz: List[float] = (100.0, 0.0, 0.0),
        frequency_hz: float = 3.5e9,
        tx_power_dbm: float = 0.0,
    ) -> Dict[str, float]:
        """Compute free-space path loss and received power.

        - tx_xyz, rx_xyz: 2D or 3D coordinates in meters
        - frequency_hz: carrier frequency
        - tx_power_dbm: transmit power in dBm

        Returns: {distance_m, path_loss_db, rx_power_dbm}
        """
        tx = np.array(tx_xyz, dtype=float)
        rx = np.array(rx_xyz, dtype=float)
        # Normalize to same dimensionality
        if tx.shape[0] != rx.shape[0]:
            dim = max(tx.shape[0], rx.shape[0])
            tx = np.pad(tx, (0, dim - tx.shape[0]))
            rx = np.pad(rx, (0, dim - rx.shape[0]))

        distance_m = float(np.linalg.norm(tx - rx))
        if distance_m <= 0:
            distance_m = 1e-3  # avoid log(0)

        c = 299_792_458.0
        wavelength_m = c / frequency_hz
        # FSPL = 20 log10(4πd/λ)
        path_loss_db = 20.0 * math.log10(4.0 * math.pi * distance_m / wavelength_m)
        rx_power_dbm = tx_power_dbm - path_loss_db
        return {
            "distance_m": distance_m,
            "path_loss_db": path_loss_db,
            "rx_power_dbm": rx_power_dbm,
        }

    @mcp.tool()
    def ideal_constellation(modulation: str = "16QAM") -> Dict[str, List[Dict[str, float]]]:
        """Return ideal I/Q points for a given modulation (BPSK/QPSK/16QAM/64QAM)."""
        points = _constellation_points(modulation)
        iq = [{"i": float(np.real(s)), "q": float(np.imag(s))} for s in points]
        return {"modulation": modulation.upper(), "points": iq}

    @mcp.tool()
    def simulate_constellation(
        modulation: str = "16QAM",
        snr_db: float = 20.0,
        num_symbols: int = 2000,
        channel: str = "awgn",
        seed: int | None = 1,
    ) -> Dict[str, object]:
        """Generate noisy constellation samples for quick visualization.

        - snr_db is Es/N0 in dB (symbol SNR)
        - channel: "awgn" or "rayleigh"
        Returns: dict with arrays of I/Q coordinates (length num_symbols)
        """
        rng = np.random.default_rng(seed)
        m, mapper, demapper = _get_mapper_demapper(modulation)
        symbols = mapper(rng.integers(0, m, size=num_symbols))

        snr_linear = 10.0 ** (snr_db / 10.0)
        # Average symbol energy is normalized to 1.
        noise_var = 1.0 / (2.0 * snr_linear)
        noise = np.sqrt(noise_var) * (rng.standard_normal(num_symbols) + 1j * rng.standard_normal(num_symbols))

        if channel.lower() == "rayleigh":
            h = (rng.standard_normal(num_symbols) + 1j * rng.standard_normal(num_symbols)) / np.sqrt(2.0)
            y = h * symbols + noise
            # perfect CSI equalization for visualization
            y_eq = y / np.where(np.abs(h) > 1e-12, h, 1.0)
            obs = y_eq
        else:
            obs = symbols + noise

        return {
            "modulation": modulation.upper(),
            "snr_db": float(snr_db),
            "channel": channel.lower(),
            "i": np.real(obs).astype(float).tolist(),
            "q": np.imag(obs).astype(float).tolist(),
        }

    @mcp.tool()
    def plot_constellation(
        modulation: str = "64QAM",
        snr_db_list: List[float] = (-5.0, 15.0),
        channel: str = "awgn",
        num_symbols: int = 2000,
        seed: int | None = 1,
    ) -> Dict[str, object]:
        """Generate and plot constellation diagrams; returns base64-encoded PNGs.

        Returns: { images: [ { snr_db, png_base64 } ] }
        """
        if not _HAVE_MPL:
            return {"error": "matplotlib is not available; cannot plot"}

        images = []
        for snr_db in snr_db_list:
            sim = simulate_constellation(modulation=modulation, snr_db=float(snr_db), num_symbols=num_symbols, channel=channel, seed=seed)
            i = np.array(sim["i"], dtype=float)
            q = np.array(sim["q"], dtype=float)

            fig, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(i, q, s=6, alpha=0.5, edgecolors="none")
            ax.set_title(f"{modulation.upper()} @ {float(snr_db):.1f} dB ({channel.lower()})")
            ax.set_xlabel("In-phase")
            ax.set_ylabel("Quadrature")
            ax.grid(True)
            ax.set_aspect("equal", adjustable="box")

            buf = io.BytesIO()
            fig.tight_layout()
            fig.savefig(buf, format="png", dpi=150)
            plt.close(fig)
            buf.seek(0)
            b64 = base64.b64encode(buf.read()).decode("ascii")
            images.append({"snr_db": float(snr_db), "png_base64": b64})

        return {"modulation": modulation.upper(), "channel": channel.lower(), "images": images}

    @mcp.tool()
    def ber_curve(
        modulation: str = "QPSK",
        snr_db_list: List[float] = (0.0, 5.0, 10.0, 15.0, 20.0),
        channel: str = "awgn",
        num_bits: int = 200_000,
        seed: int | None = 1,
    ) -> Dict[str, object]:
        """Estimate BER over a list of SNRs for AWGN or Rayleigh channels.

        - SNR is Es/N0 in dB
        - num_bits rounded to multiple of bits per symbol
        """
        rng = np.random.default_rng(seed)
        m, mapper, demapper = _get_mapper_demapper(modulation)
        bps = int(math.log2(m))

        n_bits = int(num_bits // bps * bps)
        n_syms = n_bits // bps
        bits = rng.integers(0, 2, size=n_bits, dtype=np.int8)
        syms = mapper(_bits_to_integers(bits, bps))

        out_snr = []
        out_ber = []
        for snr_db in snr_db_list:
            snr_linear = 10.0 ** (float(snr_db) / 10.0)
            noise_var = 1.0 / (2.0 * snr_linear)
            noise = np.sqrt(noise_var) * (
                rng.standard_normal(n_syms) + 1j * rng.standard_normal(n_syms)
            )

            if channel.lower() == "rayleigh":
                h = (rng.standard_normal(n_syms) + 1j * rng.standard_normal(n_syms)) / np.sqrt(2.0)
                y = h * syms + noise
                y_eq = y / np.where(np.abs(h) > 1e-12, h, 1.0)
                obs = y_eq
            else:
                obs = syms + noise

            hard = demapper(obs)
            ber = float(np.mean(hard != bits))
            out_snr.append(float(snr_db))
            out_ber.append(ber)

        return {"modulation": modulation.upper(), "snr_db": out_snr, "ber": out_ber, "channel": channel.lower()}

    @mcp.tool()
    def plot_ber(
        modulation: str = "QPSK",
        snr_db_list: List[float] = (0.0, 5.0, 10.0, 15.0, 20.0),
        channels: List[str] = ("awgn", "rayleigh"),
        num_bits: int = 200_000,
        seed: int | None = 1,
    ) -> Dict[str, object]:
        """Plot BER curves for one or more channels; returns base64 PNG.

        Returns: { png_base64 }
        """
        if not _HAVE_MPL:
            return {"error": "matplotlib is not available; cannot plot"}

        fig, ax = plt.subplots(figsize=(6, 4))
        for ch in channels:
            res = ber_curve(modulation=modulation, snr_db_list=list(snr_db_list), channel=ch, num_bits=num_bits, seed=seed)
            ax.semilogy(res["snr_db"], res["ber"], marker="o", label=ch.lower())
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("BER")
        ax.grid(True, which="both")
        ax.set_title(f"BER - {modulation.upper()}")
        ax.legend()
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode("ascii")
        return {"modulation": modulation.upper(), "png_base64": b64}


# ------------------------ helpers ------------------------


def _constellation_points(modulation: str) -> np.ndarray:
    m = modulation.upper()
    # Prefer Sionna definitions when available for consistency with literature
    if _HAVE_SIONNA:
        try:
            if m == "BPSK":
                const = _SionnaConstellation("psk", 1, normalize=True)
            elif m == "QPSK":
                const = _SionnaConstellation("psk", 2, normalize=True)
            elif m == "16QAM":
                const = _SionnaConstellation("qam", 4, normalize=True)
            elif m == "64QAM":
                const = _SionnaConstellation("qam", 6, normalize=True)
            else:
                const = None
            if const is not None:
                pts = const.points  # type: ignore[attr-defined]
                # Convert TF tensor to numpy complex64
                pts_np = np.array(pts.numpy()).astype(np.complex64)
                return pts_np
        except Exception:
            # Fallback to NumPy definitions below
            pass
    if m == "BPSK":
        points = np.array([-1, 1], dtype=float)
        return points.astype(complex)
    if m == "QPSK":
        pts = np.array([
            -1 - 1j,
            -1 + 1j,
            1 - 1j,
            1 + 1j,
        ]) / np.sqrt(2.0)
        return pts
    if m == "16QAM":
        re_im = np.array([-3, -1, 1, 3], dtype=float)
        grid = np.array([x + 1j * y for y in re_im for x in re_im])
        grid /= np.sqrt((np.mean(np.abs(grid) ** 2)))
        return grid
    if m == "64QAM":
        re_im = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=float)
        grid = np.array([x + 1j * y for y in re_im for x in re_im])
        grid /= np.sqrt((np.mean(np.abs(grid) ** 2)))
        return grid
    raise ValueError(f"Unsupported modulation: {modulation}")


def _get_mapper_demapper(modulation: str):
    mname = modulation.upper()
    points = _constellation_points(mname)
    m = len(points)
    bps = int(math.log2(m))

    # Gray mapping for common constellations
    if mname == "BPSK":
        mapping = np.array([0, 1])
    elif mname == "QPSK":
        # Gray mapping around the unit circle
        mapping = np.array([0, 1, 3, 2])
    else:
        # For square QAM, use binary-to-Gray per dimension
        side = int(np.sqrt(m))
        def bin_to_gray(x: int) -> int:
            return x ^ (x >> 1)
        idx = []
        for yi in range(side):
            for xi in range(side):
                gi = bin_to_gray(xi)
                gj = bin_to_gray(yi)
                idx.append(gj * side + gi)
        mapping = np.array(idx)

    # Reorder points by Gray mapping
    pts = points[mapping]

    def mapper(symbol_indices: np.ndarray) -> np.ndarray:
        return pts[np.asarray(symbol_indices) % m]

    # Build a demapper that returns hard bits (0/1) for each bit position
    def demapper(received: np.ndarray) -> np.ndarray:
        # compute nearest neighbor indices
        # Use broadcasting to compute distances efficiently
        d2 = np.abs(received[:, None] - pts[None, :]) ** 2
        nn = np.argmin(d2, axis=1)
        # Convert indices to bits (inverse of mapping)
        inv_mapping = np.empty_like(mapping)
        inv_mapping[mapping] = np.arange(m)
        sym_ids = inv_mapping[nn]
        bits = _integers_to_bits(sym_ids, bps)
        return bits

    return m, mapper, demapper


def _bits_to_integers(bits: np.ndarray, bps: int) -> np.ndarray:
    return np.packbits(bits, bitorder="big").view(np.uint8)[: (len(bits) // 8)]


def _integers_to_bits(values: np.ndarray, bps: int) -> np.ndarray:
    # Convert integers [0, 2^bps) to bit array (length len(values)*bps)
    values = np.asarray(values, dtype=np.uint64)
    out = np.zeros(values.size * bps, dtype=np.int8)
    for i in range(bps):
        out[i::bps] = ((values >> (bps - 1 - i)) & 1).astype(np.int8)
    return out


