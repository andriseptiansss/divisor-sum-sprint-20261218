#!/usr/bin/env python3
"""Divisor Sum Sprint: Fastest Python.

Reads the single input file in /input (line 1 is N, then N integers
X with 2 <= X <= 2^62 - 1) and writes sigma(X), the sum of all
positive divisors of X, one per line, to /output/<id>.out.

Method, tuned for speed in pure Python:
  * strip the factor 2 by bit tricks and small odd primes by one
    gcd against their primorial (C-speed), extracting only the
    primes that actually divide;
  * deterministic Miller-Rabin for 64-bit integers (the Sinclair
    base set), using built-in pow(a, d, n);
  * perfect-square shortcut via isqrt, so squares of large primes
    never reach rho;
  * Pollard-Brent rho with batched gcd (batch 256, the running
    product reduced mod n every 8 steps -- measured faster than
    reducing every step or building the batch product with
    math.prod) and a rotating polynomial constant / start, so the
    known x^2+1-from-2 failure cases just move to the next constant;
  * memoised factorisations, so repeated X are free.
"""

import os
from math import gcd, isqrt

# Odd primes up to 47 and their product, for one-gcd trial division.
_SMALL = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
_PRIMORIAL = 1
for _p in _SMALL:
    _PRIMORIAL *= _p

# Deterministic Miller-Rabin bases for n < 2^64 (Jim Sinclair's set).
_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)

_cache = {}


def _is_prime(n):
    """Deterministic primality for n < 2^64; n odd, n > 47, no small factor."""
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    for a in _BASES:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_brent(n):
    """Return a nontrivial factor of composite odd n."""
    if n % 3 == 0:
        return 3
    c = 1
    while True:
        y = 2 + c
        g = 1
        r = 1
        q = 1
        ys = y
        x = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = r - k
                if lim > 256:
                    lim = 256
                done = 0
                while done < lim:
                    step = lim - done
                    if step > 8:
                        step = 8
                    for _ in range(step):
                        y = (y * y + c) % n
                        q *= x - y
                    q %= n
                    done += step
                g = gcd(q, n)
                k += 256
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1  # this polynomial cycled; try the next constant


def _factor(n, out):
    """Add the prime factorisation of n (> 1) into dict out."""
    while True:
        if n == 1:
            return
        # Factor 2 by bit tricks.
        if n & 1 == 0:
            e = (n & -n).bit_length() - 1
            out[2] = out.get(2, 0) + e
            n >>= e
            continue
        # Small odd primes via one gcd.
        g = gcd(n, _PRIMORIAL)
        if g > 1:
            for p in _SMALL:
                if g % p == 0:
                    e = 0
                    while n % p == 0:
                        n //= p
                        e += 1
                    out[p] = out.get(p, 0) + e
                    if n == 1:
                        return
            continue
        break
    if _is_prime(n):
        out[n] = out.get(n, 0) + 1
        return
    r = isqrt(n)
    if r * r == n:
        sub = {}
        _factor(r, sub)
        for p, e in sub.items():
            out[p] = out.get(p, 0) + 2 * e
        return
    d = _pollard_brent(n)
    _factor(d, out)
    _factor(n // d, out)


def sigma(x):
    v = _cache.get(x)
    if v is not None:
        return v
    fac = {}
    _factor(x, fac)
    total = 1
    for p, e in fac.items():
        # (p^(e+1) - 1) / (p - 1), exact integer arithmetic.
        total *= (pow(p, e + 1) - 1) // (p - 1)
    _cache[x] = total
    return total


def main():
    in_dir = "/input"
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read().split()
    nums = [int(tok) for tok in data[1:]]
    out = "\n".join(str(sigma(x)) for x in nums) + "\n"
    os.makedirs("/output", exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join("/output", out_name), "w") as f:
        f.write(out)


if __name__ == "__main__":
    main()
