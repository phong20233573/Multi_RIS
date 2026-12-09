"""Continue the interrupted single-transmission M-PAM AWGN simulation."""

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

from src.per_awgn_mpam import DEFAULT_PACKETS, DEFAULT_SEED, make_packets, simulate_point

START_SNR_BY_M = {8: 17.0, 16: 0.0}
STOP_SNR_DB = 30.0
STEP_SNR_DB = 0.5
CSV_FIELDS = (
    "SNR_i_dB",
    "SNR_i_linear",
    "M",
    "N_total",
    "N_failed",
    "PER",
    "Status",
    "Seed",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continue the interrupted M=8 and M=16 AWGN PER sweeps."
    )
    parser.add_argument("--packets", type=int, default=DEFAULT_PACKETS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from per_awgn_mpam_continuation.csv if it exists.",
    )
    args = parser.parse_args()

    if args.packets < 1:
        parser.error("--packets must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    return args


def save_checkpoint(path: Path, rows: list[dict]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
    temporary_path.replace(path)


def load_checkpoint(path: Path, packets: int, seed: int) -> list[dict]:
    if not path.exists():
        return []

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        if int(row["Seed"]) != seed:
            raise ValueError(
                f"Checkpoint seed {row['Seed']} does not match --seed {seed}."
            )
        if row["Status"] == "measured" and int(row["N_total"]) != packets:
            raise ValueError(
                "Checkpoint packet count does not match --packets."
            )

    return rows


def make_row(
    snr_db: float,
    M: int,
    packets: int,
    failed: int | str,
    per: float | str,
    status: str,
    seed: int,
) -> dict:
    return {
        "SNR_i_dB": snr_db,
        "SNR_i_linear": 10.0 ** (snr_db / 10.0),
        "M": M,
        "N_total": packets,
        "N_failed": failed,
        "PER": per,
        "Status": status,
        "Seed": seed,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "per_awgn_mpam_continuation.csv"
    if args.resume:
        rows = load_checkpoint(csv_path, args.packets, args.seed)
    else:
        rows = []

    packet_payloads, codewords = make_packets(args.packets, args.seed)
    started = time.perf_counter()
    print(
        "Continuation schedule: M=8 from 17.0 dB, then M=16 from 0.0 dB.",
        flush=True,
    )
    for M, start_snr_db in START_SNR_BY_M.items():
        snr_points = np.arange(
            start_snr_db,
            STOP_SNR_DB + STEP_SNR_DB / 2.0,
            STEP_SNR_DB,
        )
        existing = {
            round(float(row["SNR_i_dB"]), 8): row
            for row in rows
            if int(row["M"]) == M
        }
        stopped_after_zero = False

        for snr_index, snr_db in enumerate(snr_points):
            snr_db = float(snr_db)
            key = round(snr_db, 8)

            if stopped_after_zero:
                if key not in existing:
                    row = make_row(
                        snr_db, M, 0, "", "", "skipped_after_zero", args.seed
                    )
                    rows.append(row)
                    existing[key] = row
                continue

            prior_row = existing.get(key)
            if prior_row is not None:
                if prior_row["Status"] == "skipped_after_zero":
                    stopped_after_zero = True
                elif float(prior_row["PER"]) == 0.0:
                    stopped_after_zero = True
                continue

            print(
                f"Starting M={M}-PAM at SNR_i={snr_db:.1f} dB",
                flush=True,
            )
            point_seed = args.seed + M * 1_000_003 + snr_index
            noise_rng = np.random.default_rng(point_seed)
            failed, per = simulate_point(
                packet_payloads,
                codewords,
                M,
                snr_db,
                noise_rng,
                args.batch_size,
            )
            row = make_row(
                snr_db,
                M,
                args.packets,
                failed,
                per,
                "measured",
                args.seed,
            )
            rows.append(row)
            existing[key] = row
            save_checkpoint(csv_path, rows)

            print(
                f"SNR_i={snr_db:4.1f} dB | M={M:2d} | "
                f"failed={failed}/{args.packets} | PER={per:.6g}",
                flush=True,
            )

            if failed == 0:
                stopped_after_zero = True
                for skipped_snr_db in snr_points[snr_index + 1:]:
                    skipped_snr_db = float(skipped_snr_db)
                    skipped_key = round(skipped_snr_db, 8)
                    if skipped_key not in existing:
                        skipped_row = make_row(
                            skipped_snr_db,
                            M,
                            0,
                            "",
                            "",
                            "skipped_after_zero",
                            args.seed,
                        )
                        rows.append(skipped_row)
                        existing[skipped_key] = skipped_row
                save_checkpoint(csv_path, rows)
                break

        if stopped_after_zero:
            print(f"Stopping M={M}: zero failures observed.", flush=True)

    measured_rows = [row for row in rows if row["Status"] == "measured"]
    fig, ax = plt.subplots(figsize=(9, 6))
    for M in START_SNR_BY_M:
        modulation_rows = sorted(
            (row for row in measured_rows if int(row["M"]) == M),
            key=lambda row: float(row["SNR_i_dB"]),
        )
        if not modulation_rows:
            continue
        snr_db = np.asarray(
            [float(row["SNR_i_dB"]) for row in modulation_rows]
        )
        per = np.asarray([float(row["PER"]) for row in modulation_rows])
        per_for_plot = np.where(per > 0.0, per, 0.5 / args.packets)
        ax.semilogy(
            snr_db,
            per_for_plot,
            marker="o",
            markersize=3,
            label=f"{M}-PAM continuation",
        )

    ax.set_xlabel("Instantaneous SNR, $\\gamma_i$ (dB)")
    ax.set_ylabel("Packet error rate (PER)")
    ax.set_title("Continuation only: M=8 remainder and M=16")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend()
    ax.text(
        0.01,
        0.01,
        "Zero observed errors are shown at 0.5/N; CSV PER remains 0.",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
    )
    fig.tight_layout()
    plot_path = args.output_dir / "per_awgn_mpam_continuation.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(f"\nCompleted in {time.perf_counter() - started:.1f} s")
    print("Checkpoint/CSV:", csv_path)
    print("Continuation plot:", plot_path)


if __name__ == "__main__":
    main()
