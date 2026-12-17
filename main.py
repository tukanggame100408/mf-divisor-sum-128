"""make.fun * divisor-sum sprint.

Reads up to 128 integers (each <= 2**62 - 1) from the first file in
MAKEFUN_INPUT_DIR and writes the sum of all positive divisors of each,
one per line, to ``<stem>.out`` in MAKEFUN_OUTPUT_DIR.

Strategy: batch out small prime factors with gcd(x, primorial), then finish
anything left over with Miller-Rabin + Brent's variant of Pollard rho.
"""

import math
import os
import random  # noqa: F401  (kept for parity with the reference entry)
from math import gcd, isqrt

LIMIT = 100000
SQRT_LIMIT = isqrt(LIMIT)

# Sieve of Eratosthenes: is_prime_flags[i] is truthy iff i is prime.
_sieve = bytearray(b"\x01") * (LIMIT + 1)
_sieve[0:2] = b"\x00\x00"
for _i in range(2, SQRT_LIMIT + 1):
    if _sieve[_i]:
        _sieve[_i * _i:: _i] = b"\x00" * (((LIMIT - _i * _i) // _i) + 1)
del _i

PRIMES = [i for i in range(2, LIMIT + 1) if _sieve[i]]
P = math.prod(PRIMES)  # primorial: one gcd strips every factor below 1e5


def is_prime(n):
    """Deterministic Miller-Rabin for every n < 3.3e24."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        a %= n
        if a == 0:
            # a is a multiple of n: the witness carries no information.
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        m = s - 1
        while m:
            x = x * x % n
            if x == n - 1:
                break
            m -= 1
        else:
            return False
    return True


def pollard(n):
    """Brent's cycle-finding rho; returns a non-trivial factor of odd n."""
    if n % 2 == 0:
        return 2
    g = gcd
    c = 1
    while True:
        y = 2
        r = 1
        gv = 1
        while gv == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            q = 1
            ys = y
            # Batch 128 steps into one gcd via a running product.
            while k < r and gv == 1:
                ys = y
                e = r - k
                if e > 128:
                    e = 128
                for _ in range(e):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                gv = g(q, n)
                k += 128
            r <<= 1
        if gv == n:
            # Batch overshot: replay the last block step by step.
            gv = 1
            while gv == 1:
                ys = (ys * ys + c) % n
                gv = g(x - ys, n)
        if gv < n:
            return gv
        c += 1


def factor_rec(m, out):
    """Split m into primes with an explicit stack (no recursion limit)."""
    stack = [m]
    while stack:
        v = stack.pop()
        if v == 1:
            continue
        if is_prime(v):
            out.append(v)
            continue
        r = isqrt(v)
        if r * r == v:  # perfect square: descend on both halves
            stack.append(r)
            stack.append(r)
            continue
        d = pollard(v)
        stack.append(d)
        stack.append(v // d)


def factor(x):
    """Return the sorted prime factorisation of x."""
    out = []
    while True:
        d = gcd(x, P)
        if d == 1:
            break
        # d is P-restricted: peel its primes out of the primorial table.
        m = d
        for p in PRIMES:
            if p * p > m:
                break
            while m % p == 0:
                out.append(p)
                m //= p
        if m > 1:
            out.append(m)  # leftover prime > sqrt(d), possibly composite-free
        x //= d
    if x > 1:
        factor_rec(x, out)
    out.sort()
    return out


def divisor_sum(fac):
    """sigma(n) from its sorted factorisation: prod of (p^(k+1)-1)/(p-1)."""
    res = 1
    i = 0
    L = len(fac)
    while i < L:
        p = fac[i]
        j = i
        s = 1
        pk = 1
        while j < L and fac[j] == p:
            pk *= p
            s += pk
            j += 1
        res *= s
        i = j
    return res


def solve(tok, cache):
    key = int(tok)
    hit = cache.get(key)
    if hit is not None:
        return hit
    val = str(divisor_sum(factor(key)))
    cache[key] = val
    return val


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outp, exist_ok=True)

    names = sorted(os.listdir(inp))
    if not names:
        return
    fn = names[0]

    with open(os.path.join(inp, fn)) as src:
        data = src.read().split()

    n = int(data[0]) if data else 0
    toks = [t for t in data[1:1 + n] if t]

    cache = {}
    lines = [solve(t, cache) for t in toks]

    # ".in" -> ".out" regardless of extension length; never leave a double dot.
    stem = os.path.splitext(fn)[0]
    with open(os.path.join(outp, stem + ".out"), "w") as fh:
        if lines:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
