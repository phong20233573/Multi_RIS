"""Plain ARQ with physical M-PAM and RS(255,223).

Two simulators live here:

* simulate_arq             single-stream ARQ (schemes A and B). Same behaviour
                           as the former harq.simulate_arq.
* simulate_two_stream_arq  two parallel branches with AMC + ARQ (scheme C),
                           simulated asynchronously (event-driven clocks).

ARQ principle
-------------
Every attempt sends the full RS(255,223) codeword through y = h*x + n and the
receiver detects ONLY that attempt (no soft information is kept from earlier
attempts, unlike Chase Combining). The packet is delivered when RS recovers the
payload; otherwise it is sent again until M_max + 1 attempts were used, then
dropped. Dropped packets still consume channel time.

Because nothing is combined, nothing forces the constellation to stay the same:
with reselect_M=True (default) AMC picks M again from the channel of EVERY
attempt, which is what "AMC + ARQ" means. reselect_M=False keeps the M chosen
at the first attempt (the former harq.py behaviour).

Asynchronous two-stream model
-----------------------------
Both branches carry the same number of bits per attempt, but an attempt lasts
255*8/log2(M) symbols, so branches using different M finish at different
instants. Each branch keeps its own clock (in symbols) and never waits for the
other one. The program handles one attempt per loop iteration, but only to
process events in time order; the simulated time of the two branches overlaps.

This module does not import cc_harq.py or harq.py. The result dict has the
same keys as before, so compare_schemes.py can consume it unchanged.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.modulation import demodulate_mpam_imdd, modulate_mpam_imdd
from src.per_model import AWGN_VARIANCE, amc_select
from src.rs_codec import create_codec, decode_codeword, encode_payload


# =============================================================================
# 1. Shared helpers
# =============================================================================
def _select_M(gamma, theta_db, M_fixed):
    """Pick M from the AMC thresholds; below the lowest one use the smallest M."""
    if M_fixed is not None:
        return int(M_fixed)
    M = amc_select(gamma, theta_db)
    return int(M if M else min(theta_db.keys()))


def _validate_rs(rs):
    n, k, s = rs["n"], rs["k"], rs["s"]
    if (n, k, s) != (255, 223, 8):
        raise ValueError("This implementation requires RS(255,223), s=8.")
    return n, k, s


def _check_gain(h):
    h = float(h)
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError("Channel gain h must be finite and strictly positive.")
    return h


def _new_result():
    return {
        "delivered": 0,
        "dropped": 0,
        "total_symbols": 0.0,
        "delay_sum": 0,
        "delay_symbols_sum": 0.0,
        "stream_symbols": [],
        "stream_delivered": [],
        "elapsed_symbols": 0.0,
    }


# =============================================================================
# 2. Per-packet ARQ state
# =============================================================================
def _arq_new_packet(codec, k, rng):
    """Draw a payload and RS-encode it. Modulation is done per attempt (M may change)."""
    payload = rng.integers(0, 256, size=k, dtype=np.uint8)
    codeword = encode_payload(codec, payload)
    return {
        "payload": payload,
        "codeword": codeword,
        "bits": np.unpackbits(codeword),
        "symbols": {},          # cache: M -> modulated symbols of this codeword
        "M": 0,
        "attempt": 0,
        "air_symbols": 0.0,     # total symbols spent on this packet
    }


def _arq_symbols(packet, M):
    """Modulated codeword for constellation M (computed once per M and cached)."""
    if M not in packet["symbols"]:
        bits = packet["bits"]
        padding = (-bits.size) % int(np.log2(M))
        if padding:
            bits = np.pad(bits, (0, padding))
        packet["symbols"][M] = modulate_mpam_imdd(bits, M)
    return packet["symbols"][M]


def _arq_choose_M(packet, h, theta_db, M_fixed, reselect_M):
    """First attempt: AMC from this h. Retransmissions: AMC again or keep M."""
    if packet["attempt"] == 0 or reselect_M:
        packet["M"] = _select_M(h * h, theta_db, M_fixed)
    return packet["M"]


def _arq_attempt(packet, h, M, rng):
    """One attempt: y = h*x + n, equalize, hard decision on THIS attempt only.

    Returns
    -------
    decoded : np.ndarray[uint8]  n detected bytes
    step    : int                symbols spent by this attempt
    """
    h = _check_gain(h)
    x = _arq_symbols(packet, M)
    noise = rng.normal(0.0, np.sqrt(AWGN_VARIANCE), size=x.size)
    y = h * x + noise
    detected = demodulate_mpam_imdd(y / h, M)
    decoded = np.packbits(detected[: packet["bits"].size])

    packet["attempt"] += 1
    step = int(x.size)
    packet["air_symbols"] += step
    return decoded, step


def _arq_settle(result, packet, success, M_max):
    """Update counters after an attempt. Returns True if the packet leaves the system."""
    if success:
        result["delivered"] += 1
        result["delay_sum"] += packet["attempt"]
        result["delay_symbols_sum"] += packet["air_symbols"]
        return True
    if packet["attempt"] >= M_max + 1:
        result["dropped"] += 1
        return True
    return False


# =============================================================================
# 3. Single-stream ARQ (schemes A and B)
# =============================================================================
def simulate_arq(h_stream, rs, theta_db, M_fixed, M_max, N, rng, reselect_M=True):
    """Single-stream ARQ. Each attempt (including retransmissions) uses one timeslot.

    M_fixed=4 (schemes A/B) -> constant 4-PAM, reselect_M has no effect.
    M_fixed=None            -> AMC; reselect_M decides whether M is re-picked on
                               every retransmission or kept from the first attempt.
    """
    n, k, s = _validate_rs(rs)
    codec = create_codec(n, k, s)
    result = _new_result()
    processed = 0
    tslot = 0
    packet = None

    while processed < N and tslot < len(h_stream):
        h = h_stream[tslot]
        tslot += 1
        if packet is None:
            packet = _arq_new_packet(codec, k, rng)

        M = _arq_choose_M(packet, h, theta_db, M_fixed, reselect_M)
        decoded, step = _arq_attempt(packet, h, M, rng)
        result["total_symbols"] += step
        success = decode_codeword(codec, decoded, [], packet["payload"])

        if _arq_settle(result, packet, success, M_max):
            processed += 1
            packet = None

    if processed < N:
        raise RuntimeError("Channel stream exhausted before processing all packets.")
    result["stream_symbols"] = [result["total_symbols"]]
    result["stream_delivered"] = [result["delivered"]]
    result["elapsed_symbols"] = result["total_symbols"]
    return result


# =============================================================================
# 4. Asynchronous two-stream AMC + ARQ (scheme C)
# =============================================================================
def simulate_two_stream_arq(
    h1, h2, rs, theta_db, M_max, N, rng, M_fixed=None, reselect_M=True
):
    """Two parallel branches with independent clocks (event-driven, asynchronous).

    * The branch whose clock is smallest (the one that is free first) acts next
      (ties -> branch 0).
    * If it is idle it takes the next packet from the shared N-packet queue.
    * Every attempt picks M with AMC from the channel sample of that attempt
      (reselect_M=True) or keeps the M of the first attempt (reselect_M=False).
    * After an attempt the branch clock advances by the real duration of the
      attempt (255*8/log2(M) symbols); the next attempt starts right after it
      (feedback delay is not modelled).

    Channel model: block fading, one independent sample per attempt, taken from
    the branch's own stream in order (h1 for branch 0, h2 for branch 1). This is
    equivalent to time-slot indexing only because the generated channel is
    i.i.d. over time.

    Result keys are those of the other simulators. stream_symbols[i] is the busy
    time of branch i and elapsed_symbols the wall-clock time to finish N packets.
    """
    n, k, s = _validate_rs(rs)
    codec = create_codec(n, k, s)
    result = _new_result()
    streams = (h1, h2)
    branches = [
        {"packet": None, "clock": 0.0, "idx": 0, "delivered": 0},
        {"packet": None, "clock": 0.0, "idx": 0, "delivered": 0},
    ]
    queue = N
    processed = 0

    while processed < N:
        # Branches that still have work: a packet in flight or packets in queue.
        active = [
            i for i in (0, 1)
            if branches[i]["packet"] is not None or queue > 0
        ]
        if not active:
            raise RuntimeError("No branch has work but packets are unprocessed.")
        # The branch that becomes free first acts next (ties -> branch 0).
        i = min(active, key=lambda j: (branches[j]["clock"], j))
        branch = branches[i]

        if branch["idx"] >= len(streams[i]):
            raise RuntimeError(
                "Channel stream exhausted before processing all packets."
            )
        h = streams[i][branch["idx"]]
        branch["idx"] += 1

        if branch["packet"] is None:
            queue -= 1
            branch["packet"] = _arq_new_packet(codec, k, rng)

        packet = branch["packet"]
        M = _arq_choose_M(packet, h, theta_db, M_fixed, reselect_M)
        decoded, step = _arq_attempt(packet, h, M, rng)
        branch["clock"] += step
        result["total_symbols"] += step
        success = decode_codeword(codec, decoded, [], packet["payload"])

        if success:
            branch["delivered"] += 1
        if _arq_settle(result, packet, success, M_max):
            processed += 1
            branch["packet"] = None

    result["stream_symbols"] = [branches[0]["clock"], branches[1]["clock"]]
    result["stream_delivered"] = [branches[0]["delivered"], branches[1]["delivered"]]
    result["elapsed_symbols"] = max(branches[0]["clock"], branches[1]["clock"])
    return result