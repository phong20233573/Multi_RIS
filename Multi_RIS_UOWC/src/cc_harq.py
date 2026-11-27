"""CC-HARQ (Chase Combining HARQ) simulation with physical M-PAM and RS(255,223).

Principle
---------
* Every (re)transmission sends the SAME full RS(255,223) codeword (255 bytes)
  with the SAME M-PAM constellation chosen at the first attempt (AMC runs once
  per packet; different constellations cannot be combined).
* The receiver keeps the analog samples of all attempts and combines them with
  Maximum-Ratio Combining (MRC) BEFORE the hard decision:

      y_i = h_i * x + n_i,            n_i ~ N(0, AWGN_VARIANCE)
      z   = sum_i(h_i * y_i) / sum_i(h_i ** 2)
          = x + sum_i(h_i * n_i) / sum_i(h_i ** 2)

  The equalized noise variance becomes AWGN_VARIANCE / sum_i(h_i ** 2), i.e.
  the effective SNR is gamma_eff = sum_i(gamma_i) with gamma_i = h_i ** 2.
* z is passed to demodulate_mpam_imdd -> bytes -> RS decoder (no erasures).
  The packet is delivered when RS recovers the payload; otherwise it is sent
  again until M_max + 1 attempts have been used, then dropped.

This module does not import harq.py, so harq.py can import it without a
circular dependency. The result dict has the same keys as harq.py, so
compare_schemes.py can consume it unchanged.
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
    """Pick M for the first attempt; below the lowest AMC threshold use the smallest M."""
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
# 2. Per-packet CC-HARQ state
# =============================================================================
def _cc_new_packet(codec, k, M, rng):
    """Draw a payload, RS-encode it, modulate ONCE and create the combiner state.

    The symbols x are computed a single time and reused by every retransmission
    (Chase Combining resends exactly the same symbols).
    """
    payload = rng.integers(0, 256, size=k, dtype=np.uint8)
    codeword = encode_payload(codec, payload)

    bits = np.unpackbits(codeword)
    n_bits = int(bits.size)
    padding = (-n_bits) % int(np.log2(M))
    if padding:
        bits = np.pad(bits, (0, padding))
    symbols = modulate_mpam_imdd(bits, M)

    return {
        "payload": payload,
        "codeword": codeword,
        "M": int(M),
        "symbols": symbols,                    # x, identical in every attempt
        "n_bits": n_bits,                      # drops modulation padding in packbits
        "acc": np.zeros(symbols.size),         # sum_i h_i * y_i
        "gain_sum": 0.0,                       # sum_i h_i ** 2
        "attempt": 0,
        "air_symbols": 0.0,                    # total symbols spent on this packet
    }


def _cc_attempt(state, h, rng, combine=True):
    """One attempt: y = h*x + n, MRC accumulation, hard decision on combined z.

    combine=False discards the samples of earlier attempts first, which turns
    the process into plain ARQ (only the latest attempt is detected).

    Returns
    -------
    decoded : np.ndarray[uint8]  n bytes detected from the combined signal
    step    : int                symbols spent by this attempt
    """
    h = _check_gain(h)
    x = state["symbols"]
    if not combine:
        state["acc"][:] = 0.0
        state["gain_sum"] = 0.0

    noise = rng.normal(0.0, np.sqrt(AWGN_VARIANCE), size=x.size)
    y = h * x + noise

    # MRC: keep running sums, no need to store each attempt
    state["acc"] += h * y
    state["gain_sum"] += h * h
    z = state["acc"] / state["gain_sum"]       # equalized, same amplitude scale as x

    detected = demodulate_mpam_imdd(z, state["M"])
    decoded = np.packbits(detected[: state["n_bits"]])

    state["attempt"] += 1
    step = int(x.size)
    state["air_symbols"] += step
    return decoded, step


def _cc_settle(result, state, success, M_max):
    """Update counters after an attempt. Returns True if the packet leaves the system."""
    if success:
        result["delivered"] += 1
        result["delay_sum"] += state["attempt"]
        result["delay_symbols_sum"] += state["air_symbols"]
        return True
    if state["attempt"] >= M_max + 1:
        result["dropped"] += 1
        return True
    return False


# =============================================================================
# 3. Single-stream CC-HARQ
# =============================================================================
def simulate_cc_harq(h_stream, rs, theta_db, M_max, N, rng, M_fixed=None):
    """Single-stream CC-HARQ. Each attempt (including retransmissions) uses one timeslot.

    M_fixed=None -> AMC picks M at the first attempt from gamma = h**2.
    M_fixed=4    -> fixed M (e.g. for a like-for-like comparison with 4-PAM ARQ).
    """
    n, k, s = _validate_rs(rs)
    codec = create_codec(n, k, s)
    result = _new_result()
    processed = 0
    tslot = 0
    state = None

    while processed < N and tslot < len(h_stream):
        h = h_stream[tslot]
        tslot += 1
        if state is None:
            M = _select_M(h * h, theta_db, M_fixed)
            state = _cc_new_packet(codec, k, M, rng)

        decoded, step = _cc_attempt(state, h, rng)
        result["total_symbols"] += step
        success = decode_codeword(codec, decoded, [], state["payload"])

        if _cc_settle(result, state, success, M_max):
            processed += 1
            state = None

    if processed < N:
        raise RuntimeError("Channel stream exhausted before processing all packets.")
    result["stream_symbols"] = [result["total_symbols"]]
    result["stream_delivered"] = [result["delivered"]]
    result["elapsed_symbols"] = result["total_symbols"]
    return result


# =============================================================================
# 4. Asynchronous two-stream CC-HARQ (replaces mode="ir" of harq.py)
# =============================================================================
def simulate_two_stream_cc(
    h1, h2, rs, theta_db, M_max, N, rng, M_fixed=None, combine=True
):
    """Two parallel branches with independent clocks (event-driven, asynchronous).

    Both branches carry the same number of bits per attempt, but the attempt
    lasts 255*8/log2(M) symbols, so branches using different M finish at
    different instants. Each branch therefore keeps its own clock (in symbols)
    and never waits for the other one:

    * the branch whose clock is smallest (the one that is free first) acts next;
    * if it is idle it takes the next packet from the shared N-packet queue and
      AMC picks M from the channel sample of that first attempt;
    * after an attempt its clock advances by the real duration of the attempt;
    * the next attempt of a branch starts right after the previous one (feedback
      delay is not modelled, as in the other simulators).

    Channel model: block fading, one independent sample per attempt, taken from
    the branch's own stream in order (h1 for branch 0, h2 for branch 1). This is
    equivalent to the time-slot indexing only because the generated channel is
    i.i.d. over time; time-correlated fading would need a time->sample mapping.

    combine=True  -> CC-HARQ (MRC over the attempts of one packet).
    combine=False -> plain ARQ with the same asynchronous clocks, for a
                     like-for-like comparison with scheme D.

    Result keys are those of harq.py. stream_symbols[i] is the busy time of
    branch i and elapsed_symbols the wall-clock time to finish all N packets.
    """
    n, k, s = _validate_rs(rs)
    codec = create_codec(n, k, s)
    result = _new_result()
    streams = (h1, h2)
    branches = [
        {"state": None, "clock": 0.0, "idx": 0, "delivered": 0},
        {"state": None, "clock": 0.0, "idx": 0, "delivered": 0},
    ]
    queue = N
    processed = 0

    while processed < N:
        # Branches that still have work: a packet in flight or packets in queue.
        active = [
            i for i in (0, 1)
            if branches[i]["state"] is not None or queue > 0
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

        if branch["state"] is None:
            queue -= 1
            M = _select_M(h * h, theta_db, M_fixed)
            branch["state"] = _cc_new_packet(codec, k, M, rng)

        state = branch["state"]
        decoded, step = _cc_attempt(state, h, rng, combine)
        branch["clock"] += step
        result["total_symbols"] += step
        success = decode_codeword(codec, decoded, [], state["payload"])

        if success:
            branch["delivered"] += 1
        if _cc_settle(result, state, success, M_max):
            processed += 1
            branch["state"] = None

    result["stream_symbols"] = [branches[0]["clock"], branches[1]["clock"]]
    result["stream_delivered"] = [branches[0]["delivered"], branches[1]["delivered"]]
    result["elapsed_symbols"] = max(branches[0]["clock"], branches[1]["clock"])
    return result


# =============================================================================
# 5. LEGACY lock-step two-stream CC-HARQ (kept only as a baseline)
# =============================================================================
def simulate_two_stream_cc_sync(h1, h2, rs, theta_db, M_max, N, rng, M_fixed=None):
    """LEGACY lock-step model: every branch makes exactly one attempt per timeslot.

    The timeslot ignores how many symbols an attempt lasts, so the branch with the
    shorter attempt implicitly waits for the other one without that wait being
    counted. Throughput is therefore optimistic. Use simulate_two_stream_cc.

    Two parallel branches, each running CC-HARQ independently on its own channel.

    Each branch makes at most one attempt per timeslot. The N-packet queue is
    shared; an idle branch takes a new packet and AMC picks M from that branch's
    own channel. MRC only combines attempts of the same packet on the same branch.
    """
    n, k, s = _validate_rs(rs)
    codec = create_codec(n, k, s)
    result = _new_result()
    branches = [
        {"state": None, "total": 0.0, "delivered": 0},
        {"state": None, "total": 0.0, "delivered": 0},
    ]
    streams = [h1, h2]
    queue = N
    processed = 0
    tslot = 0

    while processed < N and tslot < min(len(h1), len(h2)):
        for i, stream in enumerate(streams):
            branch = branches[i]
            h = stream[tslot]
            if branch["state"] is None:
                if queue == 0:
                    continue
                queue -= 1
                M = _select_M(h * h, theta_db, M_fixed)
                branch["state"] = _cc_new_packet(codec, k, M, rng)

            state = branch["state"]
            decoded, step = _cc_attempt(state, h, rng)
            branch["total"] += step
            result["total_symbols"] += step
            success = decode_codeword(codec, decoded, [], state["payload"])

            if success:
                branch["delivered"] += 1
            if _cc_settle(result, state, success, M_max):
                processed += 1
                branch["state"] = None
        tslot += 1

    if processed < N:
        raise RuntimeError("Channel stream exhausted before processing all packets.")
    result["stream_symbols"] = [branches[0]["total"], branches[1]["total"]]
    result["stream_delivered"] = [branches[0]["delivered"], branches[1]["delivered"]]
    result["elapsed_symbols"] = max(branches[0]["total"], branches[1]["total"])
    return result