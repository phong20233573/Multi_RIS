"""Single-transmission RS packet error curves for M-PAM over AWGN."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modulation import demodulate_mpam_imdd, modulate_mpam_imdd
from src.per_model import AWGN_VARIANCE
from src.rs_codec import create_codec, decode_codeword, encode_payload

RS = {"n": 255, "k": 223, "s": 8}
MODULATION_ORDERS = (2, 4, 8, 16)
DEFAULT_PACKETS = 100_000
DEFAULT_SEED = 0


def make_packets(num_packets: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate payloads and encode complete RS(255,223) codewords once."""
    rng = np.random.default_rng(seed)
    payloads = rng.integers(
        0, 256, size=(num_packets, RS["k"]), dtype=np.uint8
    )
    codec = create_codec(RS["n"], RS["k"], RS["s"])
    codewords = np.empty((num_packets, RS["n"]), dtype=np.uint8)

    for index, payload in enumerate(payloads):
        codewords[index] = encode_payload(codec, payload)

    return payloads, codewords


def simulate_point(
    payloads: np.ndarray,
    codewords: np.ndarray,
    M: int,
    snr_db: float,
    rng: np.random.Generator,
    batch_size: int,
) -> tuple[int, float]:
    """Return failed packets and PER for one fixed M and AWGN SNR point."""
    codec = create_codec(RS["n"], RS["k"], RS["s"])
    snr_linear = 10.0 ** (snr_db / 10.0)
    amplitude = np.sqrt(snr_linear)
    noise_sigma = np.sqrt(AWGN_VARIANCE)
    failed = 0
    num_packets = len(payloads)
    progress_interval = max(batch_size, num_packets // 20)
    next_progress = progress_interval

    for start in range(0, num_packets, batch_size):
        end = min(start + batch_size, num_packets)
        batch_words = codewords[start:end]
        batch_payloads = payloads[start:end]

        bits = np.unpackbits(batch_words, axis=1)
        tx = modulate_mpam_imdd(bits.reshape(-1), M)
        tx = tx.reshape(len(batch_words), -1)

        noise = rng.normal(0.0, noise_sigma, size=tx.shape)
        rx = amplitude * tx + noise
        equalized = rx / amplitude
        detected_bits = demodulate_mpam_imdd(equalized.reshape(-1), M)
        detected_bits = detected_bits.reshape(len(batch_words), -1)
        detected_words = np.packbits(detected_bits, axis=1)

        for received, payload in zip(detected_words, batch_payloads):
            if not decode_codeword(codec, received, [], payload):
                failed += 1

        if end >= next_progress or end == num_packets:
            print(
                f"\r    packets processed: {end:,}/{num_packets:,}",
                end="",
                flush=True,
            )
            next_progress += progress_interval

    print(flush=True)
    return failed, failed / num_packets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate single-transmission RS packet errors over AWGN."
    )
    parser.add_argument("--packets", type=int, default=DEFAULT_PACKETS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--snr-start-db", type=float, default=0.0)
    parser.add_argument("--snr-stop-db", type=float, default=30.0)
    parser.add_argument("--snr-step-db", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
    )
    args = parser.parse_args()

    if args.packets < 1:
        parser.error("--packets must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.snr_step_db <= 0:
        parser.error("--snr-step-db must be positive")
    if args.snr_stop_db < args.snr_start_db:
        parser.error("--snr-stop-db must be >= --snr-start-db")

    return args


def main() -> None:
    args = parse_args()
    snr_db_points = np.arange(
        args.snr_start_db,
        args.snr_stop_db + args.snr_step_db / 2.0,
        args.snr_step_db,
    )
    max_packet_trials = (
        len(MODULATION_ORDERS) * len(snr_db_points) * args.packets
    )
    print(
        f"Maximum workload before early stopping: "
        f"{len(MODULATION_ORDERS)} modulations x "
        f"{len(snr_db_points)} SNR points x {args.packets:,} packets "
        f"= {max_packet_trials:,} packet trials",
        flush=True,
    )
    print(f"Encoding {args.packets:,} RS packets...", flush=True)
    payloads, codewords = make_packets(args.packets, args.seed)
    print("Packet generation and RS encoding complete.", flush=True)
    noise_rng = np.random.default_rng(args.seed + 1)
    rows = []
    snr_by_M = {M: [] for M in MODULATION_ORDERS}
    per_by_M = {M: [] for M in MODULATION_ORDERS}
    started = time.perf_counter()

    for M in MODULATION_ORDERS:
        for snr_index, snr_db in enumerate(snr_db_points):
            snr_db = float(snr_db)
            print(
                f"Starting M={M}-PAM at SNR_i={snr_db:.1f} dB",
                flush=True,
            )
            failed, per = simulate_point(
                payloads,
                codewords,
                M,
                snr_db,
                noise_rng,
                args.batch_size,
            )
            snr_linear = 10.0 ** (snr_db / 10.0)
            rows.append({
                "SNR_i_dB": snr_db,
                "SNR_i_linear": snr_linear,
                "M": M,
                "N_total": args.packets,
                "N_failed": failed,
                "PER": per,
                "Status": "measured",
            })
            snr_by_M[M].append(snr_db)
            per_by_M[M].append(per)
            print(
                f"SNR_i={snr_db:4.1f} dB "
                f"(linear={snr_linear:.6g}) | M={M:2d} | "
                f"failed={failed}/{args.packets} | PER={per:.6g}",
                flush=True,
            )
            if failed == 0:
                skipped_points = snr_db_points[snr_index + 1:]
                for skipped_snr_db in skipped_points:
                    skipped_snr_db = float(skipped_snr_db)
                    rows.append({
                        "SNR_i_dB": skipped_snr_db,
                        "SNR_i_linear": 10.0 ** (skipped_snr_db / 10.0),
                        "M": M,
                        "N_total": 0,
                        "N_failed": "",
                        "PER": "",
                        "Status": "skipped_after_zero",
                    })
                if skipped_points.size:
                    print(
                        f"Stopping {M}-PAM: zero failures observed; "
                        f"skipping {skipped_points.size} higher SNR points.",
                        flush=True,
                    )
                break

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "per_awgn_mpam.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(9, 6))
    for M in MODULATION_ORDERS:
        per = np.asarray(per_by_M[M], dtype=float)
        # A log axis cannot display zero; this plotting floor does not alter CSV.
        per_for_plot = np.where(per > 0.0, per, 0.5 / args.packets)
        ax.semilogy(
            snr_by_M[M],
            per_for_plot,
            marker="o",
            markersize=3,
            label=f"{M}-PAM",
        )

    ax.set_xlabel("Instantaneous SNR, $\\gamma_i$ (dB)")
    ax.set_ylabel("Packet error rate (PER)")
    ax.set_title("RS(255,223) packet error rate over AWGN (no HARQ / AMC)")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()
    ax.text(
        0.01,
        0.01,
        "Zero observed errors are shown at 0.5/N for log plotting; CSV PER remains 0.",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )
    fig.tight_layout()
    plot_path = args.output_dir / "per_awgn_mpam.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"\nCompleted in {time.perf_counter() - started:.1f} s")
    print("CSV:", csv_path)
    print("Plot:", plot_path)


if __name__ == "__main__":
    main()
