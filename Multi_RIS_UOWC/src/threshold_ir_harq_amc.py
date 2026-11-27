"""Estimate fixed-M throughput and PER thresholds for IR-HARQ + AMC.

This standalone Monte Carlo script is deliberately limited to one receiver
architecture. It varies SNR and modulation order M, using RS(255,223) IR-HARQ
and a QoS PER target of 1e-2. The AMC selection constraint is PER <= 1e-3.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.channel import generate_composite_fading
from src import harq
from src.parameters import (
    PointingErrorConfig,
    ReceiverConfig,
    RISConfig,
    SystemConfig,
    TurbulenceConfig,
)

RS_N = 255
RS_K = 223
RS_S = 8
PAYLOAD_BITS = RS_K * RS_S
MODULATION_ORDERS = (2, 4, 8, 16)
MAX_ATTEMPTS = 4
PER_QOS = 1e-2
AMC_PER_TARGET = 1e-2
SYMBOL_RATE = 1e9


def build_config() -> SystemConfig:
    config = SystemConfig(
        ris=RISConfig(K=2, N=[6, 6]),
        turbulence=TurbulenceConfig(alpha=3.35, beta=3.19),
        pointing_error=PointingErrorConfig(
            sigma_theta=2.0e-3,
            sigma_phi=2.0e-3,
        ),
        receiver=ReceiverConfig(gamma_th_db=13.0),
    )
    config.validate()
    return config


def run_fixed_modulation(
    snr_db: float,
    M: int,
    num_packets: int,
    h_full_base: np.ndarray,
    rng: np.random.Generator,
):
    snr_linear = 10.0 ** (snr_db / 10.0)
    h_full = np.sqrt(snr_linear * h_full_base)

    result = harq.simulate_irharq(
        h_full,
        {"n": RS_N, "k": RS_K, "s": RS_S},
        {},
        M_max=MAX_ATTEMPTS - 1,
        N=num_packets,
        rng=rng,
        M_fixed=M,
    )

    acknowledged = result["delivered"]
    dropped = result["dropped"]
    total_symbols = result["total_symbols"]
    per = dropped / num_packets
    throughput_bits_per_symbol = (
        acknowledged * PAYLOAD_BITS / total_symbols
        if total_symbols > 0
        else 0.0
    )
    throughput_bps = throughput_bits_per_symbol * SYMBOL_RATE

    return {
        "SNR_dB": snr_db,
        "M": M,
        "ACK_packets": acknowledged,
        "Dropped_packets": dropped,
        "PER": per,
        "Total_symbols": total_symbols,
        "Throughput_bit_per_symbol": throughput_bits_per_symbol,
        "Throughput_bps": throughput_bps,
        "QoS_1e-2": per <= PER_QOS,
        "AMC_PER_ok": per <= AMC_PER_TARGET,
    }


def choose_amc(rows: list[dict]) -> list[dict]:
    selected = []
    for snr_db in sorted({row["SNR_dB"] for row in rows}):
        candidates = [
            row
            for row in rows
            if row["SNR_dB"] == snr_db
            and row["AMC_PER_ok"]
        ]
        if candidates:
            winner = max(
                candidates,
                key=lambda row: row["Throughput_bit_per_symbol"],
            )
        else:
            winner = {
                "SNR_dB": snr_db,
                "M": None,
                "ACK_packets": 0,
                "Dropped_packets": 0,
                "PER": None,
                "Total_symbols": 0.0,
                "Throughput_bit_per_symbol": 0.0,
                "Throughput_bps": 0.0,
                "QoS_1e-2": False,
                "AMC_PER_ok": False,
            }

        result = dict(winner)
        result["Selected_M"] = winner["M"]
        result["Selection"] = (
            f"M={winner['M']}" if winner["M"] is not None else "NO_VALID_MODULATION"
        )
        selected.append(result)
    return selected


def threshold_regions(selected: list[dict]) -> list[dict]:
    regions = []
    current_mode = None
    start = None

    for row in selected:
        mode = row["Selected_M"]
        if mode != current_mode:
            if current_mode is not None:
                regions.append({
                    "Start_SNR_dB": start,
                    "End_SNR_dB": previous,
                    "Selected_M": current_mode,
                })
            current_mode = mode
            start = row["SNR_dB"]
        previous = row["SNR_dB"]

    if current_mode is not None:
        regions.append({
            "Start_SNR_dB": start,
            "End_SNR_dB": previous,
            "Selected_M": current_mode,
        })
    return regions


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description="IR-HARQ AMC threshold Monte Carlo")
    parser.add_argument("--packets", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-db", type=float, default=0.0)
    parser.add_argument("--stop-db", type=float, default=30.0)
    parser.add_argument("--step-db", type=float, default=2.0)
    parser.add_argument("--symbol-rate", type=float, default=SYMBOL_RATE)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    return parser


def main():
    global SYMBOL_RATE

    parser = parse_args()
    args = parser.parse_args()
    if args.packets < 1:
        parser.error("--packets must be at least 1")

    SYMBOL_RATE = args.symbol_rate
    snr_points = np.arange(args.start_db, args.stop_db + args.step_db / 2.0, args.step_db)

    config = build_config()
    rng = np.random.default_rng(args.seed)
    channel_samples = generate_composite_fading(
        config,
        num_samples=args.packets * MAX_ATTEMPTS,
    )
    h_full_base = ((channel_samples[:, 0] + channel_samples[:, 1]) / config.ris.K) ** 2

    all_rows = []
    for snr_db in snr_points:
        snr_db = float(snr_db)
        print(f"SNR={snr_db:.0f} dB", flush=True)
        for M in MODULATION_ORDERS:
            row = run_fixed_modulation(
                snr_db,
                M,
                args.packets,
                h_full_base,
                rng,
            )
            all_rows.append(row)
            print(
                f"  M={M}: PER={row['PER']:.6e}, "
                f"throughput={row['Throughput_bit_per_symbol']:.6f} bit/symbol",
                flush=True,
            )

    selected = choose_amc(all_rows)
    regions = threshold_regions(selected)

    print("\nAMC selection:")
    for row in selected:
        print(f"  {row['SNR_dB']:.0f} dB -> {row['Selection']}")

    print("\nThreshold regions:")
    for region in regions:
        print(
            f"  {region['Start_SNR_dB']:.0f} to {region['End_SNR_dB']:.0f} dB "
            f"-> M={region['Selected_M']}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "ir_harq_fixed_m_results.csv",
        (
            "SNR_dB", "M", "ACK_packets", "Dropped_packets", "PER",
            "Total_symbols", "Throughput_bit_per_symbol", "Throughput_bps",
            "QoS_1e-2", "AMC_PER_ok",
        ),
        all_rows,
    )
    write_csv(
        args.output_dir / "ir_harq_amc_selection.csv",
        (
            "SNR_dB", "Selected_M", "Selection", "PER",
            "Throughput_bit_per_symbol", "Throughput_bps", "AMC_PER_ok",
        ),
        selected,
    )
    write_csv(
        args.output_dir / "ir_harq_amc_threshold_regions.csv",
        ("Start_SNR_dB", "End_SNR_dB", "Selected_M"),
        regions,
    )


if __name__ == "__main__":
    main()
