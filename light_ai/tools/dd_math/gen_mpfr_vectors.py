#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# tools/dd_math/gen_mpfr_vectors.py -- generates tools/dd_math/dd_oracle_vectors.hpp, the silicon DD oracle table.
#
# Reference values come from mpmath at 256-bit working precision (>= 80 decimal digits); the float32 results of the
# error-free transforms are rounded exactly (round-to-nearest-even, gradual underflow) from the 256-bit value.
# Inputs are drawn from a fixed-seed random.Random, so the output is byte-for-byte reproducible.
#
#   python3 tools/dd_math/gen_mpfr_vectors.py           # rewrite dd_oracle_vectors.hpp
#   python3 tools/dd_math/gen_mpfr_vectors.py --check   # exit 1 on any drift against the committed file
#
# Tolerances (u = 2^-24, tol = tol_u2 * u^2 * |expected| + floor_units * 2^-126):
#   two_sum / quick_two_sum / two_prod : bit-exact (kExact); two_prod with a residual below 2^-126 is kExactOrFtz.
#   dd_add / dd_sub : AccurateDWPlusDW, 3u^2 + O(u^3)       -> 4u^2   (Joldes, Muller, Popescu, TOMS 2017, Thm 3.2)
#   dd_mul_f        : DWTimesFP1, 1.5u^2 + O(u^3)           -> 2u^2   (ibid., Thm 4.1)
#   dd_mul          : DWTimesDW2 (fma), 5u^2                -> 6u^2   (ibid., Thm 5.3)
#   dd_div          : three float quotients (<= 2.5 ulp each, OpenCL 3.0 s7.4 without
#                     -cl-fp32-correctly-rounded-divide-sqrt) + two (dd_mul_f, dd_sub) corrections -> 16u^2
#   bernoulli_dd    : poly branch |x| < 1e-2: 1 - x/2 + c2 x^2 + c4 x^4, truncation x^6/30240 <= 0.01u^2 -> 8u^2;
#                     main branch: E = 12 + |k|/16 (Taylor + k*ln2 reduction error, k = rint(x/ln2)),
#                     m = e^x / |e^x - 1| (cancellation in e^x - 1), tol = 2 * (E * m + 14) u^2;
#                     x > 88 returns 0 (abs floor 2^-119 via floor_units); x < -36 returns -x (rel e^x <= 0.07u^2 -> 1u^2).
#   Every bounded check carries floor_units = 4 (absolute 2^-124) to absorb flushed (FTZ) sub-2^-126 low words;
#   kExactOrFtz accepts a +-0 low word only when CL_DEVICE_SINGLE_FP_CONFIG lacks CL_FP_DENORM.
import argparse
import os
import random
import sys

try:
    import mpmath
    from mpmath import mp, mpf
except ImportError:
    sys.stderr.write("gen_mpfr_vectors: mpmath is required (python3 -m pip install mpmath)\n")
    sys.exit(1)

mp.prec = 256

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, "dd_oracle_vectors.hpp")
SEED = 0x5EED_DD01

OPS = ["kTwoSum", "kQuickTwoSum", "kTwoProd", "kDdAdd", "kDdSub", "kDdMulF", "kDdMul", "kDdDiv", "kBernoulliDd"]
FLOOR = 4
TWO_M126 = mpf(2) ** -126
TWO_M149 = mpf(2) ** -149


def f32(x):
    """Round an mpf to float32 (nearest-even, gradual underflow); returns a Python float holding it exactly."""
    x = mpf(x)
    if x == 0:
        return 0.0
    if abs(x) < TWO_M126:
        return float(mpmath.nint(x / TWO_M149) * TWO_M149)
    with mp.workprec(24):
        r = +x
    if abs(r) >= mpf(2) ** 128:
        raise ValueError("float32 overflow")
    return float(r)


def f64pair(x):
    """Split an mpf into (hi, lo) doubles with hi = fl64(x), lo = fl64(x - hi)."""
    hi = float(x)
    return hi, float(mpf(x) - hi)


def dd_from(x):
    """Normalized double-float (hi, lo) of an mpf: hi = f32(x), lo = f32(x - hi)."""
    hi = f32(x)
    return hi, f32(mpf(x) - hi)


def rand_f32(rng, lo_exp, hi_exp, sign=True):
    m = mpf(rng.getrandbits(23) | (1 << 23)) / (1 << 23)
    v = m * mpf(2) ** rng.randint(lo_exp, hi_exp)
    if sign and rng.random() < 0.5:
        v = -v
    return f32(v)


def rand_dd(rng, lo_exp, hi_exp, sign=True):
    hi = mpf(rand_f32(rng, lo_exp, hi_exp, sign))
    lo = mpf(rng.getrandbits(24)) / (1 << 24) * hi * mpf(2) ** -24 * (1 if rng.random() < 0.5 else -1)
    return dd_from(hi + lo)


def val(d):
    return mpf(d[0]) + mpf(d[1])


class Table:
    def __init__(self):
        self.rows = []

    def exact(self, op, a, b, hi, lo, check="kExact"):
        self.rows.append((op, check, a, b, (float(hi), float(lo)), 0.0, 0))

    def bound(self, op, a, b, truth, tol_u2, floor=FLOOR):
        self.rows.append((op, "kBound", a, b, f64pair(truth), float(tol_u2), floor))


def emit_two_sum(t, rng):
    for i in range(40):
        a = rand_f32(rng, -20, 20)
        b = rand_f32(rng, -20 - (i % 24), 20)
        s = f32(mpf(a) + mpf(b))
        t.exact("kTwoSum", (a, 0.0), (b, 0.0), s, f32(mpf(a) + mpf(b) - s))
    for a, b in ((1.0, 2.0 ** -24), (1.0, -(2.0 ** -25)), (2.0 ** 20, 2.0 ** -3), (3.0, -3.0)):
        s = f32(mpf(a) + mpf(b))
        t.exact("kTwoSum", (a, 0.0), (b, 0.0), s, f32(mpf(a) + mpf(b) - s))


def emit_quick_two_sum(t, rng):
    for i in range(36):
        a = rand_f32(rng, -10, 10)
        b = rand_f32(rng, -34, -11 - (i % 20))
        s = f32(mpf(a) + mpf(b))
        t.exact("kQuickTwoSum", (a, 0.0), (b, 0.0), s, f32(mpf(a) + mpf(b) - s))


def emit_two_prod(t, rng):
    for _ in range(40):
        a = rand_f32(rng, -30, 30)
        b = rand_f32(rng, -30, 30)
        p = f32(mpf(a) * mpf(b))
        t.exact("kTwoProd", (a, 0.0), (b, 0.0), p, f32(mpf(a) * mpf(b) - p))
    # FTZ-sensitive: |a*b| in [2^-106, 2^-76]; dense mantissas leave a normal or subnormal residual.
    for _ in range(24):
        ea = rng.randint(-53, -38)
        eb = rng.randint(-106 - ea, -77 - ea)
        a = rand_f32(rng, ea, ea)
        b = rand_f32(rng, eb, eb)
        prod = mpf(a) * mpf(b)
        p = f32(prod)
        r = prod - p
        chk = "kExactOrFtz" if (r != 0 and abs(r) < TWO_M126) else "kExact"
        t.exact("kTwoProd", (a, 0.0), (b, 0.0), p, f32(r), chk)
    # Sparse mantissas (1 + 2^-k)(1 + 2^-j) * 2^e: residual is a single bit 2^(e-k-j) below 2^-126.
    for e, k, j in ((-90, 23, 23), (-100, 12, 23), (-80, 23, 22), (-106, 17, 19), (-76, 23, 23), (-95, 20, 21),
                    (-104, 11, 13), (-86, 21, 23)):
        a = f32((1 + mpf(2) ** -k) * mpf(2) ** (e // 2))
        b = f32((1 + mpf(2) ** -j) * mpf(2) ** (e - e // 2))
        prod = mpf(a) * mpf(b)
        p = f32(prod)
        r = prod - p
        chk = "kExactOrFtz" if (r != 0 and abs(r) < TWO_M126) else "kExact"
        t.exact("kTwoProd", (a, 0.0), (b, 0.0), p, f32(r), chk)


def emit_dd_addsub(t, rng):
    for op, sgn in (("kDdAdd", 1), ("kDdSub", -1)):
        for i in range(36):
            a = rand_dd(rng, -12, 12)
            b = rand_dd(rng, -12 - (i % 16), 12)
            t.bound(op, a, b, val(a) + sgn * val(b), 4)
        a = rand_dd(rng, -4, 4)
        b = (a[0], a[1]) if sgn < 0 else (-a[0], -a[1])
        t.bound(op, a, b, mpf(0), 4)  # exact cancellation: only the 0 floor remains
        a = (1.0, 2.0 ** -30)
        b = (-(1.0 - 2.0 ** -24) * sgn, 0.0)
        t.bound(op, a, b, val(a) + sgn * val(b), 4)  # heavy cancellation


def emit_dd_mul_f(t, rng):
    for _ in range(36):
        a = rand_dd(rng, -16, 16)
        b = rand_f32(rng, -16, 16)
        t.bound("kDdMulF", a, (b, 0.0), val(a) * mpf(b), 2)


def emit_dd_mul(t, rng):
    for _ in range(36):
        a = rand_dd(rng, -16, 16)
        b = rand_dd(rng, -16, 16)
        t.bound("kDdMul", a, b, val(a) * val(b), 6)
    # FTZ-sensitive: |a*b| in [2^-106, 2^-76], low-word partial products land below 2^-126.
    for _ in range(20):
        ea = rng.randint(-53, -38)
        eb = rng.randint(-106 - ea, -76 - ea - 1)
        a = rand_dd(rng, ea, ea)
        b = rand_dd(rng, eb, eb)
        t.bound("kDdMul", a, b, val(a) * val(b), 6)
    for e, k, j in ((-90, 23, 23), (-104, 17, 19), (-78, 22, 23), (-98, 12, 23)):
        a = dd_from((1 + mpf(2) ** -k) * mpf(2) ** (e // 2) * (1 + mpf(2) ** -40))
        b = dd_from((1 + mpf(2) ** -j) * mpf(2) ** (e - e // 2) * (1 - mpf(2) ** -41))
        t.bound("kDdMul", a, b, val(a) * val(b), 6)


def emit_dd_div(t, rng):
    for _ in range(36):
        a = rand_dd(rng, -12, 12)
        b = rand_dd(rng, -12, 12)
        t.bound("kDdDiv", a, b, val(a) / val(b), 16)
    for a, b in (((1.0, 0.0), (3.0, 0.0)), ((2.0, 0.0), (7.0, 0.0)), ((1.0, 0.0), dd_from(mpmath.pi))):
        t.bound("kDdDiv", a, b, val(a) / val(b), 16)


def bern_truth(x):
    return x / mpmath.expm1(x)


def bern_bound(t, xd):
    x = val(xd)
    truth = bern_truth(x)
    xh = xd[0]
    if abs(xh) < 1.0e-2:
        t.bound("kBernoulliDd", xd, (0.0, 0.0), truth, 8)
        return
    if xh > 88.0:
        # Returns 0; |truth| <= 89 e^-88 < 2^-119 = 128 * 2^-126.
        t.bound("kBernoulliDd", xd, (0.0, 0.0), truth, 0, 128)
        return
    if xh < -36.0:
        t.bound("kBernoulliDd", xd, (0.0, 0.0), truth, 1)
        return
    k = int(mpmath.nint(mpf(f32(mpf(xh) * mpf(f32(1 / mpmath.log(2)))))))
    m = mpmath.exp(x) / abs(mpmath.expm1(x))
    e_red = 12 + abs(k) / 16.0
    tol = 2 * (e_red * m + 14)
    t.bound("kBernoulliDd", xd, (0.0, 0.0), truth, float(mpmath.nstr(tol, 6)))


def emit_bernoulli(t, rng):
    # Near zero, |x| in [2^-40, 2^-4], both signs; dd inputs with a live low word.
    for _ in range(28):
        bern_bound(t, rand_dd(rng, -40, -5))
    # Around the 1e-2f crossover.
    c = mpf(f32(mpf("0.01")))
    for d in (-3, -2, -1, 0, 1, 2, 3):
        for s in (1, -1):
            hi = f32(s * (c + d * mpf(2) ** -30))
            bern_bound(t, (hi, 0.0))
    # Normal range.
    for _ in range(28):
        hi = f32(mpf(rng.uniform(-35.5, 87.5)))
        bern_bound(t, dd_from(mpf(hi) * (1 + mpf(rng.uniform(-1, 1)) * mpf(2) ** -25)))
    for hi in (1.0, -1.0, 0.5, 10.0, -10.0, 36.0, -36.0, 70.0, 80.0, 87.75, 88.0):
        bern_bound(t, (hi, 0.0))
    # Asymptotes.
    for hi in (88.0078125, 89.0, 100.0, 120.0, -36.03125, -40.0, -60.0, -87.0):
        bern_bound(t, (hi, 0.0))


def hexs(x):
    """Shortest exact hex-float spelling of a Python float (trailing zero nibbles stripped)."""
    if x == 0.0:
        return "-0x0p+0" if str(x).startswith("-") else "0x0p+0"
    mant, exp = x.hex().split("p")
    mant = mant.rstrip("0").rstrip(".")
    return mant + "p" + exp


def fmt_f(x):
    return hexs(x) + "f"


def fmt_d(x):
    return hexs(x)


def fmt_tol(x):
    return repr(float(x))


def render(rows):
    out = []
    out.append("// SPDX-License-Identifier: MIT")
    out.append("// tools/dd_math/dd_oracle_vectors.hpp -- GENERATED by tools/dd_math/gen_mpfr_vectors.py; do not edit by hand.")
    out.append("// Silicon DD oracle for kernels/dd_math.clh (biocore_dd_oracle); mpmath 256-bit references, see the generator")
    out.append("// header for the per-function tolerance derivation. Regenerate and verify with --check.")
    out.append("#pragma once")
    out.append("")
    out.append("#include <array>")
    out.append("#include <cstddef>")
    out.append("#include <cstdint>")
    out.append("")
    out.append("namespace dd_oracle")
    out.append("{")
    out.append("    // Kernel op codes; must match the switch in biocore_dd_oracle (kernels/dd_math.clh).")
    out.append("    enum class DdOp : std::uint32_t")
    out.append("    {")
    for i, op in enumerate(OPS):
        out.append("        %s = %du," % (op, i))
    out.append("    };")
    out.append("")
    out.append("    enum class DdCheck : std::uint32_t")
    out.append("    {")
    out.append("        kExact = 0u,       // hi and lo bit-identical (+-0 equal)")
    out.append("        kExactOrFtz = 1u,  // hi exact; lo exact, or +-0 when the device lacks CL_FP_DENORM (counted)")
    out.append("        kBound = 2u,       // |err| <= tol_u2 * 2^-48 * |exp| + floor_units * 2^-126")
    out.append("    };")
    out.append("")
    out.append("    struct DdOracleVector")
    out.append("    {")
    out.append("        DdOp op;")
    out.append("        DdCheck check;")
    out.append("        float a_hi;")
    out.append("        float a_lo;")
    out.append("        float b_hi;")
    out.append("        float b_lo;")
    out.append("        double exp_hi;")
    out.append("        double exp_lo;")
    out.append("        double tol_u2;")
    out.append("        std::uint32_t floor_units;")
    out.append("    };")
    out.append("")
    out.append("    inline constexpr std::size_t kNumDdOps = %du;" % len(OPS))
    out.append("    inline constexpr std::array<const char*, kNumDdOps> kDdOpNames = {")
    names = ["two_sum", "quick_two_sum", "two_prod", "dd_add", "dd_sub", "dd_mul_f", "dd_mul", "dd_div", "bernoulli_dd"]
    out.append("        { " + ", ".join('"%s"' % n for n in names) + " } };")
    out.append("")
    out.append("    inline constexpr std::array<DdOracleVector, %du> kDdOracleVectors = { {" % len(rows))
    for op, chk, a, b, e, tol, floor in rows:
        out.append("        { DdOp::%s, DdCheck::%s, %s, %s, %s, %s," % (op, chk, fmt_f(a[0]), fmt_f(a[1]), fmt_f(b[0]), fmt_f(b[1])))
        out.append("          %s, %s, %s, %du }," % (fmt_d(e[0]), fmt_d(e[1]), fmt_tol(tol), floor))
    out.append("    } };")
    out.append("}  // namespace dd_oracle")
    out.append("")
    text = "\n".join(out)
    for ln in text.splitlines():
        if len(ln) > 140:
            raise ValueError("line exceeds 140 columns: " + ln)
    text.encode("ascii")
    return text


def build():
    rng = random.Random(SEED)
    t = Table()
    emit_two_sum(t, rng)
    emit_quick_two_sum(t, rng)
    emit_two_prod(t, rng)
    emit_dd_addsub(t, rng)
    emit_dd_mul_f(t, rng)
    emit_dd_mul(t, rng)
    emit_dd_div(t, rng)
    emit_bernoulli(t, rng)
    return render(t.rows)


def main():
    ap = argparse.ArgumentParser(description="Generate the DD silicon oracle vector table.")
    ap.add_argument("--check", action="store_true", help="fail on any drift against the committed header")
    args = ap.parse_args()
    text = build()
    if args.check:
        try:
            with open(OUT_PATH, "r", encoding="ascii") as fh:
                cur = fh.read()
        except OSError as exc:
            sys.stderr.write("gen_mpfr_vectors: cannot read %s: %s\n" % (OUT_PATH, exc))
            return 1
        if cur != text:
            sys.stderr.write("gen_mpfr_vectors: DRIFT in %s; regenerate\n" % OUT_PATH)
            return 1
        print("gen_mpfr_vectors: --check OK (%d lines, no drift)" % text.count("\n"))
        return 0
    with open(OUT_PATH, "w", encoding="ascii") as fh:
        fh.write(text)
    print("gen_mpfr_vectors: wrote %s" % OUT_PATH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
