#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_goldbach.py
==================

Finite computational study of the least prime summand in Goldbach partitions.

For an even integer ``n >= 4`` define

    p_min(n) = min { p : p is prime and n - p is prime }

that is, the smaller member of the most lopsided Goldbach partition of ``n``.
The two summands are unordered, so ``p_min(n) <= n // 2`` always holds.

For every even ``n`` in a range this program tests

    Claim A:  p_min(n) <= 1.0 * (ln n)^2
    Claim B:  p_min(n) <= 3.3 * (ln n)^2

and reports the violation counts, the record highs of ``p_min(n)``, the
largest observed values of the normalised ratio ``p_min(n) / (ln n)^2``, and
a reproducibility fingerprint for the run.

Scope
-----
This is a finite numerical experiment. It is **not** a proof of Goldbach's
conjecture, and it does not establish either inequality for all even ``n``.

* A single even ``n`` with no representation would refute Goldbach outright.
  Finding none in ``[4, N]`` says nothing about ``n > N``.
* "0 violations of Claim B up to ``N``" means exactly that. A counterexample
  at some ``n > N`` is not excluded by this computation.
* Claim A *is* refuted in range, and that refutation is rigorous for the
  stated range, because it rests on explicit, reproducible values of ``n``
  and ``p_min(n)``.

Any statement about infinitely many ``n`` needs a mathematical argument, not
a larger sieve.

Usage
-----
::

    python3 verify_goldbach.py                   # full run to 4e6
    python3 verify_goldbach.py --limit 1000000   # shorter range
    python3 verify_goldbach.py --selftest        # correctness tests only
    python3 verify_goldbach.py --json out.json --csv records.csv
    python3 verify_goldbach.py --progress

Requires only the Python standard library (3.8 or newer).

Authorship
----------
=================  ======================================================
Author             Kalpit Talele
Record tag         kalpit_talele_solved
Record date        2026-12-07
Scope              Computational verification of ``p_min(n)`` statistics
                   up to 4 x 10^6, reproducing the Claim A / Claim B
                   results below. This is an authorship and
                   reproducibility record for the computation. It is
                   not, and must not be read as, a proof of Goldbach's
                   conjecture.
=================  ======================================================

Results reproduced by this program at the date above::

    Claim                              Result (n <= 4x10^6)   Status
    A: p_min(n) <= (ln n)^2            4,498 violations       refuted in range
    B: p_min(n) <= 3.3 (ln n)^2        0 violations           holds in range, unproven
    Goldbach: no even n without a pair 0 found                consistent, unproven

Licence
-------
MIT License. Copyright (c) 2026 Kalpit Talele.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from typing import Any, Dict, Final, List, Optional, Sequence, Tuple, TypedDict

# ---------------------------------------------------------------------------
# Authorship record
# ---------------------------------------------------------------------------

__author__: Final = "Kalpit Talele"
__version__: Final = "2.1"
__license__: Final = "MIT"
__copyright__: Final = "Copyright (c) 2026 Kalpit Talele"

AUTHOR: Final = "Kalpit Talele"
RECORD_TAG: Final = "kalpit_talele_solved"
RECORD_DATE: Final = "2026-12-07"
VERSION: Final = "2.1"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# fmt: off
DEFAULT_START: Final = 6            # first even n tested
DEFAULT_LIMIT: Final = 4_000_000    # last n tested, inclusive
CLAIM_A_CONST: Final = 1.0          # Claim A: p_min(n) <= 1.0 * (ln n)^2
CLAIM_B_CONST: Final = 3.3          # Claim B: p_min(n) <= 3.3 * (ln n)^2
TOP_RATIOS: Final = 10              # how many extreme ratios to list
SELFTEST_UPTO: Final = 3000         # default upper bound for the self-test
# fmt: on

# Candidate values supplied for cross-checking. They are never used to decide
# a result: the program computes p_min(n) itself and only reports whether the
# reported values agree. A mismatch is information, not an error.
CANDIDATES: Final[Dict[int, int]] = {
    194_470: 383,
    413_572: 389,
    503_222: 523,
    1_077_422: 601,
    3_526_958: 727,
    3_807_404: 751,
}

# Keys that hold timing measurements rather than results. They are excluded
# from the fingerprint and dropped by --no-timing, so that two runs can be
# compared byte for byte.
TIMING_KEYS: Final[Tuple[str, ...]] = ("t_sieve_s", "t_total_s")

# Report rules. Kept as constants so every section lines up.
_RULE: Final = "-" * 78
_HEAVY_RULE: Final = "=" * 78

# Type aliases, for readability only.
Primes = Sequence[int]
NumberPair = Tuple[int, int]


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


class CandidateRow(TypedDict):
    """One row of the supplied-values cross-check."""

    n: int
    reported: int
    computed: Optional[int]
    status: str


class Result(TypedDict):
    """Everything a sweep produces. Serialised verbatim by ``--json``."""

    author: str
    record_tag: str
    record_date: str
    version: str
    start: int
    limit: int
    claim_a_const: float
    claim_b_const: float
    even_integers_checked: int
    primes_in_range: int
    violations_a: int
    violations_b: int
    first_a_violation: Optional[NumberPair]
    last_a_violation: Optional[NumberPair]
    no_representation: List[int]
    records: List[NumberPair]
    max_ratio: float
    max_ratio_at: Optional[NumberPair]
    top_ratios: List[Tuple[float, int, int]]
    candidates: List[CandidateRow]
    checksum_p_min: int
    result_fingerprint: str
    t_sieve_s: float
    t_total_s: float


# ---------------------------------------------------------------------------
# Sieve of Eratosthenes
# ---------------------------------------------------------------------------


def sieve(limit: int) -> bytearray:
    """
    Build a primality table for ``0 <= k <= limit``.

    Args:
        limit: Largest integer the table must cover.

    Returns:
        A bytearray ``s`` where ``s[k] == 1`` if and only if ``k`` is prime.

    Raises:
        ValueError: If ``limit`` is negative.
    """
    if limit < 0:
        raise ValueError("limit must be non-negative")

    s = bytearray(b"\x01") * (limit + 1)
    s[0] = 0
    if limit >= 1:
        s[1] = 0

    # Cross out composites starting at i*i. Slice assignment does the work in
    # C, which is far faster than a Python loop over multiples.
    for i in range(2, math.isqrt(limit) + 1):
        if s[i]:
            start = i * i
            count = (limit - start) // i + 1
            s[start::i] = b"\x00" * count

    return s


def primes_up_to(limit: int, is_prime: bytearray) -> List[int]:
    """
    Collect every prime ``p <= limit`` from a sieve table.

    Args:
        limit: Inclusive upper bound.
        is_prime: Table returned by :func:`sieve`, covering at least ``limit``.

    Returns:
        The primes up to ``limit`` in increasing order.
    """
    return [p for p in range(2, limit + 1) if is_prime[p]]


# ---------------------------------------------------------------------------
# Least prime summand
# ---------------------------------------------------------------------------


def p_min(n: int, is_prime: bytearray, primes: Primes) -> Optional[int]:
    """
    Return the smallest prime ``p`` such that ``n - p`` is also prime.

    Because ``p`` and ``n - p`` are interchangeable, the smallest valid ``p``
    never exceeds ``n // 2``, so the scan stops there.

    Args:
        n: The even integer to split.
        is_prime: Sieve table covering at least ``n``.
        primes: Primes in increasing order, covering at least ``n // 2``.

    Returns:
        The least prime summand, or ``None`` if ``n`` has no representation.
        ``None`` would refute Goldbach for this ``n``, so callers must report
        it rather than skip it.
    """
    half = n // 2
    for p in primes:
        if p > half:
            return None
        if is_prime[n - p]:
            return p
    return None


# ---------------------------------------------------------------------------
# Independent reference implementation, used only by the self-test
# ---------------------------------------------------------------------------


def _is_prime_trial(m: int) -> bool:
    """
    Test primality by trial division, deliberately independent of the sieve.

    Args:
        m: Candidate integer.

    Returns:
        True if ``m`` is prime.
    """
    if m < 2:
        return False
    if m % 2 == 0:
        return m == 2

    d = 3
    while d * d <= m:
        if m % d == 0:
            return False
        d += 2
    return True


def _brute_p_min(n: int) -> Optional[int]:
    """
    Compute ``p_min(n)`` by exhaustive search with trial division.

    Used as the reference the fast implementation is checked against.

    Args:
        n: The even integer to split.

    Returns:
        The least prime summand, or ``None`` if there is none.
    """
    for p in range(2, n // 2 + 1):
        if _is_prime_trial(p) and _is_prime_trial(n - p):
            return p
    return None


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _verdict(failures: Sequence[Any], label: str) -> str:
    """
    Render a one-word or one-line verdict for a self-test stage.

    Args:
        failures: Whatever the stage collected; empty means success.
        label: Plural noun used when reporting failures, e.g. ``"mismatches"``.

    Returns:
        ``"OK"``, or a short summary of the first few failures.
    """
    if not failures:
        return "OK"
    return f"{len(failures)} {label}, first {list(failures)[:5]}"


def selftest(upto: int = SELFTEST_UPTO) -> bool:
    """
    Check the sieve and ``p_min`` against an independent implementation.

    Three stages are run for every even ``n`` in ``[4, upto]``: the sieve
    against trial division, ``p_min`` against a brute-force search, and a
    validity check that each reported pair really does sum to ``n`` with both
    parts prime.

    Args:
        upto: Inclusive upper bound for the test sweep.

    Returns:
        True if every stage passes.
    """
    print("SELF-TEST")
    print("-" * 72)

    is_prime = sieve(upto)
    primes = primes_up_to(upto // 2, is_prime)

    # Stage 1: the sieve must agree with trial division everywhere.
    bad = [m for m in range(upto + 1) if bool(is_prime[m]) != _is_prime_trial(m)]
    print(
        f"1. sieve vs trial division, 0..{upto}: " f"{_verdict(bad, 'disagreements')}"
    )

    # Stage 2: the fast p_min must agree with the brute-force reference.
    mismatches: List[Tuple[int, Optional[int], Optional[int]]] = []
    for n in range(4, upto + 1, 2):
        got = p_min(n, is_prime, primes)
        want = _brute_p_min(n)
        if got != want:
            mismatches.append((n, got, want))
    print(
        f"2. p_min vs brute force, even n in [4, {upto}]: "
        f"{_verdict(mismatches, 'mismatches')}"
    )

    # Stage 3: every reported pair must be a genuine Goldbach partition.
    pair_failures: List[Tuple[int, Any]] = []
    for n in range(4, upto + 1, 2):
        p = p_min(n, is_prime, primes)
        if p is None:
            pair_failures.append((n, "no representation"))
        elif not (is_prime[p] and is_prime[n - p] and p + (n - p) == n):
            pair_failures.append((n, p))
    print(
        f"3. p + (n - p) == n with both prime: "
        f"{_verdict(pair_failures, 'failures')}"
    )

    ok = not bad and not mismatches and not pair_failures
    print(f"\nSelf-test: {'PASSED' if ok else 'FAILED'}")
    return ok


# ---------------------------------------------------------------------------
# Reproducibility fingerprint
# ---------------------------------------------------------------------------


def _fingerprint(core: Dict[str, Any]) -> str:
    """
    Hash the mathematical content of a run, excluding timings.

    Two runs of the same command on any machine must produce the same
    fingerprint. If they differ, the computation itself differs.

    Args:
        core: The result fields that describe what was computed.

    Returns:
        A lowercase SHA-256 hex digest.
    """
    blob = json.dumps(core, sort_keys=True, separators=(",", ":"), default=list)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Main verification sweep
# ---------------------------------------------------------------------------


def verify(
    start: int = DEFAULT_START,
    limit: int = DEFAULT_LIMIT,
    claim_a: float = CLAIM_A_CONST,
    claim_b: float = CLAIM_B_CONST,
    progress: bool = False,
) -> Result:
    """
    Sweep every even ``n`` in ``[start, limit]`` and collect the statistics.

    Args:
        start: First even ``n`` tested. Values below 4 are raised to 4.
        limit: Last ``n`` tested, inclusive.
        claim_a: Constant for Claim A.
        claim_b: Constant for Claim B.
        progress: Print progress to stderr while the sweep runs.

    Returns:
        A :class:`Result` describing the run.

    Raises:
        ValueError: If ``limit`` is smaller than ``start``.
    """
    if start < 4:
        print(
            f"note: start {start} raised to 4 (Goldbach concerns n >= 4)",
            file=sys.stderr,
        )
        start = 4
    if start % 2:
        start += 1
    if limit < start:
        raise ValueError(f"limit ({limit}) must be >= start ({start})")

    t_start = time.perf_counter()

    is_prime = sieve(limit)
    # p_min(n) never exceeds n // 2, so primes above limit // 2 are never read.
    primes = primes_up_to(limit // 2, is_prime)
    n_primes_total = sum(is_prime)

    t_sieve = time.perf_counter() - t_start

    checked = 0
    violations_a = 0
    violations_b = 0
    first_a_violation: Optional[NumberPair] = None
    last_a_violation: Optional[NumberPair] = None
    no_representation: List[int] = []
    records: List[NumberPair] = []  # (n, p_min) at each new record high
    best_p = 0
    max_ratio = 0.0
    max_ratio_at: Optional[NumberPair] = None
    extremes: List[Tuple[float, int, int]] = []  # smallest of the top ratios
    candidate_values: Dict[int, int] = {}
    checksum = 0  # sum of p_min, a cheap fingerprint

    step = max(1, (limit - start) // 10)

    for n in range(start, limit + 1, 2):
        checked += 1
        p = p_min(n, is_prime, primes)

        if p is None:
            no_representation.append(n)
            continue

        checksum += p
        ln_sq = math.log(n) ** 2

        if p > claim_a * ln_sq:
            violations_a += 1
            if first_a_violation is None:
                first_a_violation = (n, p)
            last_a_violation = (n, p)

        if p > claim_b * ln_sq:
            violations_b += 1

        ratio = p / ln_sq
        if ratio > max_ratio:
            max_ratio = ratio
            max_ratio_at = (n, p)

        # Keep only the TOP_RATIOS largest ratios seen so far.
        if len(extremes) < TOP_RATIOS or ratio > extremes[0][0]:
            extremes.append((ratio, n, p))
            extremes.sort()
            del extremes[:-TOP_RATIOS]

        if p > best_p:
            best_p = p
            records.append((n, p))

        if n in CANDIDATES:
            candidate_values[n] = p

        if progress and n % step < 2:
            done = (n - start) / max(1, limit - start) * 100
            print(f"  ... {done:5.1f}%  n = {n:,}  p_min = {p}", file=sys.stderr)

    elapsed = time.perf_counter() - t_start

    candidate_rows: List[CandidateRow] = []
    for n, reported in sorted(CANDIDATES.items()):
        computed = candidate_values.get(n)
        if computed is None:
            status = "NOT IN RANGE"
        elif computed == reported:
            status = "MATCH"
        else:
            status = "MISMATCH"
        candidate_rows.append(
            {"n": n, "reported": reported, "computed": computed, "status": status}
        )

    return {
        "author": AUTHOR,
        "record_tag": RECORD_TAG,
        "record_date": RECORD_DATE,
        "version": VERSION,
        "start": start,
        "limit": limit,
        "claim_a_const": claim_a,
        "claim_b_const": claim_b,
        "even_integers_checked": checked,
        "primes_in_range": n_primes_total,
        "violations_a": violations_a,
        "violations_b": violations_b,
        "first_a_violation": first_a_violation,
        "last_a_violation": last_a_violation,
        "no_representation": no_representation,
        "records": records,
        "max_ratio": max_ratio,
        "max_ratio_at": max_ratio_at,
        "top_ratios": [(r, n, p) for r, n, p in reversed(extremes)],
        "candidates": candidate_rows,
        "checksum_p_min": checksum,
        "result_fingerprint": _fingerprint(
            {
                "start": start,
                "limit": limit,
                "claim_a_const": claim_a,
                "claim_b_const": claim_b,
                "even_integers_checked": checked,
                "primes_in_range": n_primes_total,
                "violations_a": violations_a,
                "violations_b": violations_b,
                "no_representation": no_representation,
                "records": records,
                "max_ratio_at": max_ratio_at,
                "checksum_p_min": checksum,
            }
        ),
        "t_sieve_s": t_sieve,
        "t_total_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _fmt_num(x: float) -> str:
    """
    Format a count with thousands separators and no decimals.

    Args:
        x: The number to format.

    Returns:
        The formatted string, e.g. ``"1,999,998"``.
    """
    return f"{x:,.0f}"


def _summary_table(res: Result) -> List[str]:
    """
    Render the headline claim table.

    Args:
        res: Results of the sweep.

    Returns:
        The lines of the table, without trailing blank line.
    """
    b = res["claim_b_const"]
    no_pair = len(res["no_representation"])

    a_status = "refuted in range" if res["violations_a"] else "holds in range"
    b_status = (
        "COUNTEREXAMPLE FOUND" if res["violations_b"] else "holds in range, unproven"
    )
    g_status = "GOLDBACH REFUTED" if no_pair else "consistent, unproven"

    return [
        "SUMMARY TABLE",
        _RULE,
        f"{'Claim':<40}{'Result in range':<22}{'Status'}",
        f"{'A: p_min(n) <= (ln n)^2':<40}"
        f"{_fmt_num(res['violations_a']) + ' violations':<22}{a_status}",
        f"{'B: p_min(n) <= ' + format(b, 'g') + ' (ln n)^2':<40}"
        f"{_fmt_num(res['violations_b']) + ' violations':<22}{b_status}",
        f"{'Goldbach: some pair for every even n':<40}"
        f"{(str(no_pair) + ' without a pair'):<22}{g_status}",
    ]


def _claim_a_counterexamples(res: Result) -> List[str]:
    """
    Describe the first and last Claim A violation, if any.

    Args:
        res: Results of the sweep.

    Returns:
        The report lines, or an empty list when Claim A never failed.
    """
    if not res["violations_a"]:
        return []

    first = res["first_a_violation"]
    last = res["last_a_violation"]
    assert first is not None and last is not None

    return [
        "Claim A, first and last violation in range:",
        f"   first: n = {first[0]:,}  p_min = {first[1]}",
        f"   last : n = {last[0]:,}  p_min = {last[1]}",
        "   Each of these is a concrete, checkable counterexample to",
        "   p_min(n) <= (ln n)^2, so Claim A is false as stated.",
        "",
    ]


def _record_table(res: Result) -> List[str]:
    """
    Render the table of record highs of ``p_min(n)``.

    Args:
        res: Results of the sweep.

    Returns:
        The lines of the table, without trailing blank line.
    """
    lines = [
        "RECORD HIGHS OF p_min(n)",
        _RULE,
        f"{'n':>12}{'p_min':>8}{'p_min/(ln n)^2':>18}",
    ]
    lines += [f"{n:>12,}{p:>8}{p / math.log(n) ** 2:>18.4f}" for n, p in res["records"]]
    return lines


def _headroom(res: Result) -> List[str]:
    """
    Report how much slack Claim B has left at the largest observed ratio.

    Args:
        res: Results of the sweep.

    Returns:
        The report lines, or an empty list when nothing was computed.
    """
    if not res["max_ratio_at"]:
        return []

    b = res["claim_b_const"]
    head = b - res["max_ratio"]
    pct = head / b * 100.0
    n_at, p_at = res["max_ratio_at"]

    lines = [
        "CLAIM B HEADROOM",
        _RULE,
        f"   largest ratio observed : {res['max_ratio']:.4f} at n = {n_at:,}, "
        f"p_min = {p_at}",
        f"   Claim B permits        : {b}",
        f"   remaining margin       : {head:.4f} ({pct:.2f}% of the constant)",
    ]
    if pct < 5.0:
        lines += [
            "   The constant sits close to the largest ratio in range, so Claim B",
            "   survives here by a narrow margin. A larger sweep may break it.",
        ]
    else:
        lines.append(
            "   The constant clears the largest ratio in range with room to spare."
        )
    return lines


def _ratio_table(res: Result) -> List[str]:
    """
    Render the largest observed ratios of ``p_min(n) / (ln n)^2``.

    Args:
        res: Results of the sweep.

    Returns:
        The lines of the table, without trailing blank line.
    """
    lines = [
        f"LARGEST OBSERVED RATIOS p_min(n) / (ln n)^2 (top {len(res['top_ratios'])})",
        _RULE,
        f"{'ratio':>10}{'n':>12}{'p_min':>8}",
    ]
    lines += [f"{ratio:>10.4f}{n:>12,}{p:>8}" for ratio, n, p in res["top_ratios"]]
    return lines


def _missing_pairs(res: Result) -> List[str]:
    """
    Report any even ``n`` left without a representation.

    Args:
        res: Results of the sweep.

    Returns:
        The report lines, or an empty list when every ``n`` was represented.
    """
    if not res["no_representation"]:
        return []
    return [
        "EVEN n WITH NO REPRESENTATION (would refute Goldbach)",
        _RULE,
        f"   count: {len(res['no_representation'])}",
        f"   first: {res['no_representation'][:10]}",
        "",
    ]


def _candidate_table(res: Result) -> List[str]:
    """
    Compare the supplied candidate values against the computed ones.

    Args:
        res: Results of the sweep.

    Returns:
        The lines of the table, without trailing blank line.
    """
    lines = [
        "CANDIDATE CROSS-CHECK (supplied values vs computed)",
        _RULE,
        f"{'n':>12}{'reported':>10}{'computed':>10}   status",
    ]

    all_match = True
    in_range = 0
    for row in res["candidates"]:
        computed = "n/a" if row["computed"] is None else str(row["computed"])
        if row["status"] in ("MATCH", "MISMATCH"):
            in_range += 1
            if row["status"] != "MATCH":
                all_match = False
        lines.append(
            f"{row['n']:>12,}{row['reported']:>10}{computed:>10}   {row['status']}"
        )

    if in_range:
        lines.append(
            f"   all in-range candidates match: {all_match} "
            f"({in_range} of {len(res['candidates'])} in range)"
        )
    else:
        lines.append(
            "   no candidate n falls in the tested range; nothing to cross-check"
        )
    return lines


def _reproducibility(res: Result) -> List[str]:
    """
    Show the checksum, fingerprint and authorship record.

    Args:
        res: Results of the sweep.

    Returns:
        The report lines, without trailing blank line.
    """
    lines = [
        "REPRODUCIBILITY",
        _RULE,
        f"   checksum, sum of p_min(n) over all tested n: "
        f"{res['checksum_p_min']:,}",
        "   result fingerprint (SHA-256, timings excluded):",
        f"      {res['result_fingerprint']}",
        "   Rerun the same command and both must be identical.",
    ]
    if "t_sieve_s" in res:
        lines.append(
            f"   sieve time {res['t_sieve_s']:.2f} s, "
            f"total {res['t_total_s']:.2f} s"
        )
    lines.append(
        f"   record {res['record_tag']} ({res['record_date']}), "
        f"author {res['author']}"
    )
    return lines


def _interpretation() -> List[str]:
    """
    State plainly what the numbers do and do not establish.

    Returns:
        The report lines, without trailing blank line.
    """
    return [
        "INTERPRETATION",
        _RULE,
        "   A finite sweep is evidence, not proof. The counts above bound",
        "   what happens for n in the tested range and nothing beyond it.",
        "   Refuting Claim A in range is rigorous, because each violation",
        "   is an explicit n with a computed p_min(n). Confirming Claim B",
        "   over a range does not establish it for all even n. Goldbach's",
        "   conjecture remains open; no computation of this kind settles it.",
    ]


def format_report(res: Result) -> str:
    """
    Build the full human-readable report for a sweep.

    Args:
        res: Results of the sweep.

    Returns:
        The report as one string, ready to print.
    """
    a, b = res["claim_a_const"], res["claim_b_const"]
    lo, hi = res["start"], res["limit"]

    out: List[str] = [
        "verify_goldbach.py  --  least prime summand of Goldbach partitions",
        f"author {res['author']}   record {res['record_tag']}   "
        f"date {res['record_date']}",
        _HEAVY_RULE,
        "",
        f"{'Even n tested':<25}: {lo:,} to {hi:,} inclusive",
        f"{'Even integers checked':<25}: {_fmt_num(res['even_integers_checked'])}",
        f"{'Primes up to ' + format(hi, ',') + '  ':<25}: "
        f"{_fmt_num(res['primes_in_range'])}",
        f"{'Claim A':<25}: p_min(n) <= {a} * (ln n)^2",
        f"{'Claim B':<25}: p_min(n) <= {b} * (ln n)^2",
        "",
        "FINITE NUMERICAL CHECK ONLY. Not a proof of Goldbach's conjecture",
        "and not a proof of either inequality for all even n.",
        "",
    ]

    out += _summary_table(res) + [""]
    out += _claim_a_counterexamples(res)
    out += _record_table(res) + [""]
    out += _headroom(res) + [""]
    out += _ratio_table(res) + [""]
    out += _missing_pairs(res)
    out += _candidate_table(res) + [""]
    out += _reproducibility(res) + [""]
    out += _interpretation()

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """
    Show a default only where one carries information.

    argparse's stock formatter appends "(default: False)" to every flag and
    "(default: None)" to every optional output path, which is noise. Values
    such as ``--limit`` keep their default, since the reader needs it.
    """

    def _get_help_string(self, action: argparse.Action) -> str:
        if action.default is None or isinstance(action.default, bool):
            return action.help or ""
        return super()._get_help_string(action) or ""


def build_parser() -> argparse.ArgumentParser:
    """
    Build the command-line parser.

    Returns:
        A configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        description="Finite check of p_min(n) statistics for Goldbach partitions.",
        formatter_class=_HelpFormatter,
    )
    parser.add_argument("--start", type=int, default=DEFAULT_START, help="first even n")
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT, help="last n, inclusive"
    )
    parser.add_argument(
        "--claim-a", type=float, default=CLAIM_A_CONST, help="constant for Claim A"
    )
    parser.add_argument(
        "--claim-b", type=float, default=CLAIM_B_CONST, help="constant for Claim B"
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="run correctness tests only, then exit",
    )
    parser.add_argument(
        "--selftest-upto",
        type=int,
        default=SELFTEST_UPTO,
        help="upper bound for the self-test sweep",
    )
    parser.add_argument("--progress", action="store_true", help="progress on stderr")
    parser.add_argument("--json", metavar="FILE", help="write full results as JSON")
    parser.add_argument("--csv", metavar="FILE", help="write record highs as CSV")
    parser.add_argument("--quiet", action="store_true", help="suppress the report")
    parser.add_argument(
        "--no-timing",
        action="store_true",
        help="omit timing fields so JSON output is byte-identical across runs",
    )
    return parser


def write_json(path: str, res: Result, no_timing: bool = False) -> None:
    """
    Write the results to ``path`` as JSON.

    Args:
        path: Destination file.
        res: Results of the sweep.
        no_timing: Drop the timing fields, making the file byte-identical
            across runs on different machines.
    """
    payload: Dict[str, Any] = dict(res)
    if no_timing:
        payload = {k: v for k, v in payload.items() if k not in TIMING_KEYS}

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=list)


def write_csv(path: str, res: Result) -> None:
    """
    Write the record highs of ``p_min(n)`` to ``path`` as CSV.

    Args:
        path: Destination file.
        res: Results of the sweep.
    """
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["n", "p_min", "ratio_to_ln_sq"])
        for n, p in res["records"]:
            writer.writerow([n, p, f"{p / math.log(n) ** 2:.6f}"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    Run the program.

    Args:
        argv: Command-line arguments, or ``None`` to read ``sys.argv``.

    Returns:
        Process exit status: 0 on success, 1 if the tested range already
        contradicts Goldbach or Claim B, 2 on a usage error.
    """
    args = build_parser().parse_args(argv)

    if args.selftest:
        return 0 if selftest(args.selftest_upto) else 1

    try:
        res = verify(args.start, args.limit, args.claim_a, args.claim_b, args.progress)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if not args.quiet:
        print(format_report(res))

    if args.json:
        write_json(args.json, res, args.no_timing)
        if not args.quiet:
            print(f"\nJSON results written to {args.json}")

    if args.csv:
        write_csv(args.csv, res)
        if not args.quiet:
            print(f"Record highs written to {args.csv}")

    # Non-zero exit if the range already contradicts Goldbach or Claim B.
    if res["no_representation"] or res["violations_b"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
