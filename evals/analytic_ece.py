"""analytic_expected_hit_ece_v1 — frozen analytic expected-hit ECE, protocol revision 3.

Implements EXACTLY the frozen metric in docs/research/analytic-ece-protocol.md
(revision 3, frozen 2026-12-21T18:54:09.546Z), whose SHA-256 is pinned below.
The protocol file is the authority; this module is a CPU-only implementation
for certification. Status per protocol: frozen for CPU implementation and
validation only; NOT adopted for promotion.

Revision 3 normative evaluation rules implemented here (protocol section 1A):
- Pinned binary64 association: every sum is SEQUENTIAL binary64 addition
  starting at +0.0, rounding after every addition (see sequential_sum).
  Builtin sum(), math.fsum, pairwise/compensated summation, reassociation,
  FMA, and extended-precision accumulation are NOT used anywhere.
- Row validation and quantities: S_p/S_t by sequential binary64 addition in
  original class order; first-index argmax with strict ">"; c_i and q_i are
  selected directly from the (widened) inputs with no arithmetic.
- Bin sums: sum_c/sum_q initialized at +0.0 and accumulated separately in
  sorted-row order; C_b and Q_b are one binary64 division each.
- Gap/weight/contribution: g_b = abs(Q_b - C_b) (one subtraction + abs),
  w_b = n_b/N (one division), contribution_b = w_b * g_b (one multiplication).
- Total: A = +0.0, contributions added in ascending bin order.
- Paired delta: one binary64 subtraction of the fully rounded arm totals.
- Acceptance (section 1A.2): F01/F02/F11A/F11B require exact positive zero
  (hex bit pattern 0x0000000000000000; negative zero fails); F03-F08, F10 and
  C01 compare against frozen references with inclusive absolute tolerance
  REFERENCE_TOL = 1e-14; invalid fixtures must raise CertificationError.
- Float32 real-data rules (section 1B/2A): used entries are widened exactly
  from float32 to binary64 before any validation or arithmetic (f32_store /
  widen_f32; widening introduces zero conversion error; float32 accumulation
  is forbidden). Validation happens INSIDE this metric, independently of any
  dataset loader; loader tolerances cannot waive the finite/nonnegative/1e-6
  rules. The 1e-6 sum rule is fail-closed, not a guarantee that float32 rows
  pass at K_MAX=16.

Scope limits (protocol sections 1.4, 1B, 4, 5, 6): first adoption retains
seed-level paired Student-t intervals only; no M1/bootstrap is implemented or
adopted here. This module evaluates NO model arm, checkpoint, C10 material,
or external dataset; all fixtures are synthetic. The independent blinded
real-data validation certificate required by section 1B is PENDING. No GPU
work. Synthetic success does not authorize adoption, train.cpp integration,
a fresh panel, or any model-arm evaluation.
"""

import hashlib
import math
import struct

METRIC_NAME = "analytic_expected_hit_ece_v1"
PROTOCOL_PATH = "docs/research/analytic-ece-protocol.md"
PROTOCOL_SHA256 = "c67af85957d90d5c480213b182bdb03bb3e0c6b40a519a928fd30882c1bb3aa5"
PROTOCOL_REVISION = 3
SUM_TOL = 1e-6          # inclusive: abs(sum - 1) <= 1e-6 accepted (fail-closed)
REFERENCE_TOL = 1e-14   # inclusive absolute fixture-reference tolerance (section 1A.2)
N_BINS = 10             # existing ten equal-mass integer edges


class CertificationError(ValueError):
    """Invalid input for certification: no metric value and no gate result."""


def sha256_file(path):
    """SHA-256 of a file's bytes (used for the frozen protocol hash check)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sequential_sum(entries):
    """Normative pinned association (protocol 1A.1): sequential binary64
    addition starting at +0.0, rounding after every addition, in the given
    order. Builtin sum()/fsum/compensated summation are deliberately NOT used.
    """
    total = 0.0
    for x in entries:
        total = total + x
    return total


def f32_store(x):
    """Store a value as IEEE-754 float32 and return the binary64 float that
    exactly represents the stored float32 (struct round-trip, round-to-nearest).
    Widening that value back to binary64 is exact (zero conversion error)."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def widen_f32(values):
    """Exact float32-to-binary64 widening (protocol 1B). A value produced by
    f32_store already is the binary64 float exactly representing the stored
    float32, so widening is the identity and introduces zero conversion error.
    Float32 accumulation is forbidden; all arithmetic happens after widening.
    """
    return [float(v) for v in values]


def bits_f64(x):
    """Hexadecimal binary64 bit pattern (big-endian, 16 hex chars) for
    independent cross-implementation comparison (protocol 1A.1/1A.2)."""
    return struct.pack(">d", float(x)).hex()


def bin_edges(n):
    """The existing ten equal-mass integer edges for N=n rows.

    lo_b = floor(b*n/10), hi_b = floor((b+1)*n/10) via integer arithmetic.
    Returns a list of 10 (lo, hi) half-open intervals in sorted-row order.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise CertificationError(f"bin_edges: N must be a positive integer, got {n!r}")
    return [((b * n) // N_BINS, ((b + 1) * n) // N_BINS) for b in range(N_BINS)]


def _as_float(x, what, index):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise CertificationError(f"row {index}: {what} entry {x!r} is not a binary64 number")
    return float(x)


def _used_entries(K, p, t, k_max, index):
    """Validate row structure and return the USED entries (first K) as floats.

    Only the first K entries are used; padding beyond K is ignored entirely
    (protocol section 1.1). Model and target option counts must agree.
    Validation happens inside the metric, independently of any loader (1B).
    """
    if isinstance(K, bool) or not isinstance(K, int):
        raise CertificationError(f"row {index}: K must be an integer, got {K!r}")
    if isinstance(k_max, bool) or not isinstance(k_max, int) or k_max < 1:
        raise CertificationError(f"row {index}: k_max must be a positive integer, got {k_max!r}")
    try:
        lp, lt = len(p), len(t)
    except TypeError:
        raise CertificationError(f"row {index}: p and t must be sequences") from None
    if lp != lt:
        raise CertificationError(
            f"row {index}: option-count mismatch (len(p)={lp} != len(t)={lt})")
    if K < 1 or K > k_max:
        raise CertificationError(f"row {index}: K={K} outside 1..k_max={k_max}")
    if K > lp:
        raise CertificationError(f"row {index}: K={K} exceeds represented entries ({lp})")
    if lp > k_max:
        raise CertificationError(f"row {index}: represented width {lp} exceeds k_max={k_max}")
    pu = [_as_float(p[k], "p", index) for k in range(K)]
    tu = [_as_float(t[k], "t", index) for k in range(K)]
    return pu, tu


def row_quantities(K, p, t, k_max, index=0, *, exact_target_sum=False):
    """Validate one row inside the metric and return (a, c, q): first-index
    argmax, confidence, expected hit. Raises CertificationError on any invalid
    input (F09, F11C, F12A, F12B). Sums use the pinned sequential binary64
    association (sequential_sum), never builtin sum()/fsum."""
    pu, tu = _used_entries(K, p, t, k_max, index)
    for k, x in enumerate(pu):
        if not math.isfinite(x):
            raise CertificationError(f"row {index}: p[{k}]={x!r} is not finite")
        if x < 0.0:
            raise CertificationError(f"row {index}: p[{k}]={x!r} is negative (no tolerance)")
    for k, x in enumerate(tu):
        if not math.isfinite(x):
            raise CertificationError(f"row {index}: t[{k}]={x!r} is not finite")
        if x < 0.0:
            raise CertificationError(f"row {index}: t[{k}]={x!r} is negative (no tolerance)")
    # Pinned association: sequential binary64 addition from +0.0, original
    # class order, rounding after every addition (protocol 1A.1 step 1).
    s_p = sequential_sum(pu)
    s_t = sequential_sum(tu)
    if abs(s_p - 1.0) > SUM_TOL:
        raise CertificationError(f"row {index}: abs(sum(p)-1)={abs(s_p - 1.0)!r} > {SUM_TOL}")
    if abs(s_t - 1.0) > SUM_TOL:
        raise CertificationError(f"row {index}: abs(sum(t)-1)={abs(s_t - 1.0)!r} > {SUM_TOL}")
    if exact_target_sum and s_t != 1.0:
        raise CertificationError(
            f"row {index}: repeated-outcome certificate requires represented sum(t) == 1.0 "
            f"exactly, got {s_t!r}; no normalization is permitted")
    # First-index argmax with strict ">" after widening; c and q are selected
    # directly from the widened inputs (no arithmetic), protocol 1A.1 step 1.
    a = 0
    best = pu[0]
    for k in range(1, len(pu)):
        if pu[k] > best:
            best = pu[k]
            a = k
    return a, pu[a], tu[a]


def analytic_expected_hit_ece_v1(rows, k_max, *, exact_target_sum=False):
    """Frozen metric (protocol revision 3, sections 1 and 1A). Returns a float.

    rows: iterable of (K, p, t) with len(p) == len(t); only the first K
    entries of each are used. Raises CertificationError on N=0 or any
    invalid row (no metric value, no gate result). All arithmetic follows the
    pinned binary64 association of protocol section 1A.1.
    """
    rows = list(rows)
    n = len(rows)
    if n == 0:
        raise CertificationError("N=0 is undefined for certification (error, not measured zero)")
    confs = []
    qs = []
    for index, row in enumerate(rows):
        try:
            K, p, t = row
        except (TypeError, ValueError):
            raise CertificationError(f"row {index}: expected a (K, p, t) triple, got {row!r}") from None
        _a, c, q = row_quantities(K, p, t, k_max, index, exact_target_sum=exact_target_sum)
        confs.append(c)
        qs.append(q)
    # Stable sort by ascending confidence; ties keep original index order.
    order = sorted(range(n), key=lambda i: confs[i])
    total = 0.0  # A = +0.0 (protocol 1A.1 step 5)
    for lo, hi in bin_edges(n):  # ascending bin order b = 0..9
        if hi <= lo:
            continue  # empty bins perform no operation; never merge/refill
        nb = hi - lo
        sum_c = 0.0  # initialized at +0.0 (protocol 1A.1 step 3)
        sum_q = 0.0
        for i in order[lo:hi]:  # sorted-row order, rounding after every addition
            sum_c = sum_c + confs[i]
            sum_q = sum_q + qs[i]
        c_b = sum_c / nb  # one binary64 division
        q_b = sum_q / nb  # one binary64 division
        gap = abs(q_b - c_b)  # one subtraction followed by absolute value
        weight = nb / n  # one binary64 division
        contribution = weight * gap  # one binary64 multiplication
        total = total + contribution  # rounding after every addition
    return total


def draw_outcome_index(t_used, u):
    """One outcome draw from a used target row (protocol section 3.2).

    Strict cumulative comparisons in class order with sequential binary64
    accumulation from +0.0: Y = first k with u < sum_{j<=k} t_j.
    Zero-probability classes are never produced. If roundoff exhausts the
    row (u >= final cumulative), select the last positive-probability class,
    never a zero-probability class.
    """
    cum = 0.0
    last_positive = -1
    for k, tk in enumerate(t_used):
        if tk > 0.0:
            last_positive = k
        cum = cum + tk
        if u < cum:
            return k
    if last_positive < 0:
        raise CertificationError("cannot draw from an all-zero target row")
    return last_positive


def build_c01_fixture():
    """Frozen certificate fixture C01 (protocol section 3.1, unchanged in rev 3).

    N=2000 rows in ten consecutive blocks of 200. Block b: q_b=(b+1)/10,
    T=[q_b, 1-q_b], reference P^R=[0.5,0.5], arm P^A=[0.1,0.9]; K=2, k_max=2.
    Returns a dict; rows are (K, p_ref, p_arm, t) tuples in original order.
    """
    block_size = 200
    blocks = N_BINS
    q_b = [(b + 1) / 10 for b in range(blocks)]
    rows = []
    for b in range(blocks):
        t = [q_b[b], 1.0 - q_b[b]]
        for _ in range(block_size):
            rows.append((2, [0.5, 0.5], [0.1, 0.9], t))
    return {
        "rows": rows,
        "k_max": 2,
        "N": blocks * block_size,
        "blocks": blocks,
        "block_size": block_size,
        "q_b": q_b,
    }


def acceptance_fixtures():
    """Frozen acceptance fixtures, protocol revision 3 sections 2 and 2A.

    Returns a list of dicts, each with:
      id       — fixture identifier (F01..F12B; F09/F10 invalid cases suffixed)
      rows     — list of (K, p, t) rows in original order (binary64 values;
                 section 2A rows are exact float32 storages widened to binary64)
      k_max    — K_MAX for the fixture
      accept   — "exact_positive_zero" | "reference" | "error" (section 1A.2)
      expected — frozen mathematical reference (nearest binary64) for
                 "reference" acceptance; F05 uses fl(fl(5.8)/fl(23))
      extra    — optional frozen facts (expected sequential sums, etc.)
    Expected values are frozen; nothing here may be tuned after implementation.
    """
    fixtures = []

    def add(fid, rows, k_max, accept, expected=None, **extra):
        entry = {"id": fid, "rows": rows, "k_max": k_max, "accept": accept}
        if expected is not None:
            entry["expected"] = expected
        entry.update(extra)
        fixtures.append(entry)

    # F01 — oracle, variable K, ties, zero classes; zero-padded to K_MAX=4.
    f01_base = [
        (2, [0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]),
        (3, [0.2, 0.5, 0.3, 0.0], [0.2, 0.5, 0.3, 0.0]),
        (4, [0.0, 0.7, 0.1, 0.2], [0.0, 0.7, 0.1, 0.2]),
        (2, [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    ]
    add("F01", f01_base + f01_base, 4, "exact_positive_zero")

    # F02 — stable ordering and within-bin cancellation.
    f02_rows = []
    for i in range(20):
        t = [0.2, 0.8] if (i + 1) % 2 == 1 else [0.8, 0.2]  # odd/even 1-based rows
        f02_rows.append((2, [0.5, 0.5], t))
    add("F02", f02_rows, 2, "exact_positive_zero")

    # F03 — first-index argmax.
    add("F03", [(3, [0.4, 0.4, 0.2], [0.2, 0.5, 0.3]) for _ in range(10)], 3,
        "reference", expected=0.2)

    # F04 — N<10 and empty bins.
    add("F04", [(2, [0.5, 0.5], [q, 1.0 - q]) for q in (0.1, 0.2, 0.3, 0.4, 0.5)], 2,
        "reference", expected=0.2)

    # F05 — non-divisible N; reference is fl(fl(5.8)/fl(23)).
    f05_rows = []
    for b, (lo, hi) in enumerate(bin_edges(23)):
        q = (b + 1) / 10
        for _ in range(lo, hi):
            f05_rows.append((2, [0.5, 0.5], [q, 1.0 - q]))
    add("F05", f05_rows, 2, "reference", expected=5.8 / 23)

    # F06/F07/F08 — known gaps.
    add("F06", [(2, [0.9, 0.1], [0.6, 0.4]) for _ in range(10)], 2, "reference", expected=0.3)
    add("F07", [(2, [0.55, 0.45], [0.9, 0.1]) for _ in range(10)], 2, "reference", expected=0.35)
    add("F08", [(2, [1.0, 0.0], [0.0, 1.0]) for _ in range(10)], 2, "reference", expected=1.0)

    # F09 — invalid inputs (each case is a separate error fixture).
    add("F09:N=0", [], 2, "error")
    add("F09:option-count-mismatch", [(2, [0.5, 0.5], [0.5, 0.5, 0.0])], 2, "error")
    add("F09:all-zero-P", [(2, [0.0, 0.0], [0.5, 0.5])], 2, "error")
    add("F09:all-zero-T", [(2, [0.5, 0.5], [0.0, 0.0])], 2, "error")
    add("F09:negative-entry", [(2, [-0.1, 1.1], [0.5, 0.5])], 2, "error")
    add("F09:non-finite-entry", [(2, [float("nan"), 0.5], [0.5, 0.5])], 2, "error")

    # F10 — sum tolerance and no normalization.
    add("F10", [(2, [0.5, 0.5000005], [0.25, 0.75]) for _ in range(10)], 2,
        "reference", expected=0.2499995)
    add("F10:rejected-P-sum", [(2, [0.5, 0.500002], [0.25, 0.75])], 2, "error")
    add("F10:rejected-T-sum", [(2, [0.5, 0.5], [0.2, 0.800002])], 2, "error")
    add("F10:rejected-negative", [(2, [-1e-12, 1.000000000001], [0.5, 0.5])], 2, "error")

    # Section 2A — float32 storage-stress fixtures (stored as float32, widened
    # exactly to binary64; P=T except the invalid cases; metric-only, not
    # eligible for repeated-outcome certificates unless sums are exactly 1.0).
    f11a_p = widen_f32([f32_store(1.0 / 8.0)] * 7 + [f32_store(1.0 / 8.0 + 2.0 ** -21)])
    add("F11A", [(8, list(f11a_p), list(f11a_p)) for _ in range(10)], 8,
        "exact_positive_zero", stored_as="float32",
        expected_sequential_sum=1.0 + 2.0 ** -21)
    f11b_p = widen_f32([f32_store(1.0 / 16.0)] * 15 + [f32_store(1.0 / 16.0 + 2.0 ** -20)])
    add("F11B", [(16, list(f11b_p), list(f11b_p)) for _ in range(10)], 16,
        "exact_positive_zero", stored_as="float32",
        expected_sequential_sum=1.0 + 2.0 ** -20)
    f11c_p = widen_f32([f32_store(1.0 / 16.0)] * 15 + [f32_store(1.0 / 16.0 + 2.0 ** -19)])
    add("F11C", [(16, list(f11c_p), list(f11c_p)) for _ in range(10)], 16,
        "error", stored_as="float32", expected_sequential_sum=1.0 + 2.0 ** -19)

    # F12A/F12B — loader-independence: the metric's own validator must reject
    # rows a looser loader would accept (section 1B/2A).
    f12a_p = widen_f32([f32_store(0.5), f32_store(0.5)])
    f12a_t = widen_f32([f32_store(0.5), f32_store(0.5005)])
    add("F12A", [(2, f12a_p, f12a_t)], 2, "error", stored_as="float32",
        expected_sum_approx=1.0005000233650208,
        note="inside loader 1e-3 sum tolerance, outside metric 1e-6 rule")
    f12b_p = widen_f32([f32_store(0.5), f32_store(0.5)])
    f12b_t = widen_f32([f32_store(-0.0000005), f32_store(1.0000005)])
    add("F12B", [(2, f12b_p, f12b_t)], 2, "error", stored_as="float32",
        expected_sum_approx=0.9999999768371595,
        expected_negative_approx=-4.999999987376214e-07,
        note="loader negative allowance must not waive the metric's strict nonnegative rule")

    return fixtures
