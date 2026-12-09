#!/usr/bin/env python3
# Copyright (c) Elliot Technologies, Inc.
# SPDX-License-Identifier: BUSL-1.1
"""Generates the Poseidon constants of the Rust circuits (poseidon_bls12381_constants.rs) and of the gnark
verifier (gnark-plonky2-verifier/poseidon/bls12381_constants.go) and, with --vectors-out, a JSON file of
test vectors.

Poseidon over the BLS12-381 scalar field, t=4, R_F=8, R_P=56, alpha=5.

The round constants and the MDS matrix are the BLS12-381 t=4 instance of the
HorizenLabs Poseidon reference implementation (`RC4` / `MDS4` in
https://github.com/HorizenLabs/poseidon2, commit 055bde3,
plain_implementations/src/poseidon/poseidon_instance_bls12.rs).

They are reproduced here with the Grain LFSR of the hadeshash reference script
`generate_params_poseidon.sage`, seeded with field=1, sbox=1, n=255, t=4,
R_F=8, R_P=56. Note the S-box seed bit: the HorizenLabs instance was generated
with sbox=1 although the permutation uses x^5 (hadeshash itself seeds x^alpha
instances with sbox=0). The optimized form (C, S, M, P) follows circomlibjs
`tools/poseidon_optimize_constants.js`.

To check the generated constants against the HorizenLabs file:

    python3 poseidon_params.py --reference poseidon_instance_bls12.rs
    cargo fmt --all

Test vectors are computed with the unoptimized permutation (ARK, S-box,
M * state per round), not with the optimized constants.
"""

import argparse
import hashlib
import json
import os

BLS12_381_R = 52435875175126190479447740508185965837690552500527637822603658699938581184513
GOLDILOCKS_P = 2**64 - 2**32 + 1
T, R_F, R_P, RATE = 4, 8, 56, 3
GRAIN_SBOX = 1


class Grain:
    def __init__(self, field, sbox, n, t, r_f, r_p):
        bits = (
            bin(field)[2:].zfill(2)
            + bin(sbox)[2:].zfill(4)
            + bin(n)[2:].zfill(12)
            + bin(t)[2:].zfill(12)
            + bin(r_f)[2:].zfill(10)
            + bin(r_p)[2:].zfill(10)
            + "1" * 30
        )
        self.state = [int(b) for b in bits]
        for _ in range(160):
            self._step()

    def _step(self):
        s = self.state
        bit = s[62] ^ s[51] ^ s[38] ^ s[23] ^ s[13] ^ s[0]
        s.pop(0)
        s.append(bit)
        return bit

    def bit(self):
        while self._step() == 0:
            self._step()
        return self._step()

    def bits(self, n):
        v = 0
        for _ in range(n):
            v = (v << 1) | self.bit()
        return v


def generate(p, n, t, r_f, r_p):
    g = Grain(1, GRAIN_SBOX, n, t, r_f, r_p)
    rc = []
    for _ in range((r_f + r_p) * t):
        v = g.bits(n)
        while v >= p:
            v = g.bits(n)
        rc.append(v)
    while True:
        rand = [g.bits(n) % p for _ in range(2 * t)]
        while len(set(rand)) != len(rand):
            rand = [g.bits(n) % p for _ in range(2 * t)]
        xs, ys = rand[:t], rand[t:]
        if any((x + y) % p == 0 for x in xs for y in ys):
            continue
        return rc, [[pow(x + y, -1, p) for y in ys] for x in xs]


def mat_inv(p, a):
    m = len(a)
    b = [list(a[i]) + [int(i == j) for j in range(m)] for i in range(m)]
    for c in range(m):
        piv = next(i for i in range(c, m) if b[i][c] % p)
        b[c], b[piv] = b[piv], b[c]
        inv = pow(b[c][c], -1, p)
        b[c] = [x * inv % p for x in b[c]]
        for i in range(m):
            if i != c and b[i][c]:
                f = b[i][c]
                b[i] = [(x - f * y) % p for x, y in zip(b[i], b[c])]
    return [row[m:] for row in b]


def mat_mul(p, a, b):
    m = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(m)) % p for j in range(m)] for i in range(m)]


def vec_mul_mat(p, v, a):
    m = len(a)
    return [sum(v[i] * a[i][j] for i in range(m)) % p for j in range(m)]


def mat_mul_vec(p, a, v):
    return [sum(x * y for x, y in zip(row, v)) % p for row in a]


def transpose(a):
    return [list(r) for r in zip(*a)]


def optimize(p, t, r_f, r_p, rc, mds):
    m = transpose(mds)
    minv = mat_inv(p, m)
    half = r_f // 2

    c = list(rc[:t])
    for r in range(half - 1):
        c += vec_mul_mat(p, rc[(r + 1) * t:(r + 2) * t], minv)
    partial = []
    acc = rc[(half + r_p) * t:(half + r_p + 1) * t]
    for r in range(half + r_p - 1, half - 1, -1):
        accp = vec_mul_mat(p, acc, minv)
        partial.append(accp[0])
        accp[0] = 0
        acc = [(accp[k] + rc[r * t + k]) % p for k in range(t)]
    c += vec_mul_mat(p, acc, minv)
    c += partial[::-1]
    for r in range(half + r_p, r_f + r_p - 1):
        c += vec_mul_mat(p, rc[(r + 1) * t:(r + 2) * t], minv)

    sparse = []
    cur = m
    for _ in range(r_p):
        m_hat = [row[1:] for row in cur[1:]]
        w = [cur[i][0] for i in range(1, t)]
        wp = mat_mul_vec(p, mat_inv(p, m_hat), w)
        sparse.append([cur[0][0]] + wp + cur[0][1:])
        mp = [[int(i == j) if (i == 0 or j == 0) else cur[i][j] for j in range(t)] for i in range(t)]
        cur = mat_mul(p, m, mp)
    s = [x for row in reversed(sparse) for x in row]
    return c, s, m, cur


def permute_reference(p, t, r_f, r_p, rc, mds, state):
    state = list(state)
    for r in range(r_f + r_p):
        state = [(x + rc[r * t + i]) % p for i, x in enumerate(state)]
        if r < r_f // 2 or r >= r_f // 2 + r_p:
            state = [pow(x, 5, p) for x in state]
        else:
            state[0] = pow(state[0], 5, p)
        state = mat_mul_vec(p, mds, state)
    return state


def permute_optimized(p, t, r_f, r_p, c, s, m, pm, state):
    half = r_f // 2
    mix = lambda st, mat: [sum(mat[j][i] * st[j] for j in range(t)) % p for i in range(t)]
    st = [(x + c[i]) % p for i, x in enumerate(state)]
    for i in range(half - 1):
        st = [(pow(x, 5, p) + c[(i + 1) * t + k]) % p for k, x in enumerate(st)]
        st = mix(st, m)
    st = [(pow(x, 5, p) + c[half * t + k]) % p for k, x in enumerate(st)]
    st = mix(st, pm)
    for i in range(r_p):
        st[0] = (pow(st[0], 5, p) + c[(half + 1) * t + i]) % p
        base = (2 * t - 1) * i
        new0 = sum(s[base + j] * st[j] for j in range(t)) % p
        for k in range(1, t):
            st[k] = (st[k] + st[0] * s[base + t + k - 1]) % p
        st[0] = new0
    for i in range(half - 1):
        st = [(pow(x, 5, p) + c[(half + 1) * t + r_p + i * t + k]) % p for k, x in enumerate(st)]
        st = mix(st, m)
    st = [pow(x, 5, p) for x in st]
    return mix(st, m)


def hash_no_pad(perm, gl):
    state = [0] * T
    for i in range(0, len(gl), RATE * 3):
        chunk = gl[i:i + RATE * 3]
        for j in range(0, len(chunk), 3):
            state[j // 3 + 1] = sum(x << (64 * k) for k, x in enumerate(chunk[j:j + 3]))
        state = perm(state)
    return state[0]


def hash_out_to_goldilocks(v):
    b = v.to_bytes(32, "little")
    return [int.from_bytes(b[i:i + 7], "little") for i in range(0, 32, 7)]


def rust_constants(c, s, m, pm):
    out = [
        "// Portions of this file are derived from succinctx",
        "// Copyright (c) 2023 Succinct Labs",
        "// Licensed under the MIT License. See THIRD_PARTY_NOTICES for details.",
        "",
        "// Generated by poseidon_params.py. Do not edit.",
        "",
        "use ff::{Field, PrimeField};",
        "use lazy_static::lazy_static;",
        "",
        "use super::field::Fr;",
        "",
        "lazy_static! {",
        "    pub static ref C_CONSTANTS: Vec<Fr> = load_c_constants();",
        "    pub static ref S_CONSTANTS: Vec<Fr> = load_s_constants();",
        "    pub static ref M_MATRIX: Vec<Vec<Fr>> = load_m_matrix();",
        "    pub static ref P_MATRIX: Vec<Vec<Fr>> = load_p_matrix();",
        "}",
    ]
    entry = '    %s = Fr::from_str_vartime(\n        "%d",\n    )\n    .unwrap();'
    for name, vals in (("c_constants", c), ("s_constants", s)):
        out += ["", "fn load_%s() -> Vec<Fr> {" % name]
        out += ["    let mut %s = vec![Fr::ZERO; %d];" % (name, len(vals)), ""]
        out += [entry % ("%s[%d]" % (name, i), v) for i, v in enumerate(vals)]
        out += ["", "    %s" % name, "}"]
    for name, mat in (("m_matrix", m), ("p_matrix", pm)):
        out += ["", "fn load_%s() -> Vec<Vec<Fr>> {" % name]
        out += ["    let mut %s = vec![vec![Fr::ZERO; %d]; %d];" % (name, T, T), ""]
        out += [entry % ("%s[%d][%d]" % (name, i, j), mat[i][j]) for i in range(T) for j in range(T)]
        out += ["", "    %s" % name, "}"]
    return "\n".join(out) + "\n"


GO_HEADER = """package poseidon

// Poseidon constants for the BLS12-381 scalar field: t=4, R_F=8, R_P=56, alpha=5.
// Round constants and the MDS matrix are RC4 / MDS4 of the HorizenLabs Poseidon reference implementation
// (https://github.com/HorizenLabs/poseidon2, plain_implementations/src/poseidon/poseidon_instance_bls12.rs).
// They are stored in the optimized form of circomlibjs poseidon_optimize_constants.js.
// Generated by circuit/src/poseidon_bls12381/poseidon_params.py. Do not edit.

import (
	"math/big"
)

var cConstants []*big.Int
var sConstants []*big.Int
var mMatrix [][]*big.Int
var pMatrix = make([][]*big.Int, 4)

func init() {
	cConstants = make([]*big.Int, 88)
	sConstants = make([]*big.Int, 392)

	mMatrix = make([][]*big.Int, 4)
	pMatrix = make([][]*big.Int, 4)

	for i := 0; i < 4; i++ {
		mMatrix[i] = make([]*big.Int, 4)
		pMatrix[i] = make([]*big.Int, 4)
	}

"""


def go_constants(c, s, m, pm):
    entry = '\t%s, _ = new(big.Int).SetString("%d", 10)'
    out = []
    for name, vals in (("cConstants", c), ("sConstants", s)):
        out += [entry % ("%s[%d]" % (name, i), v) for i, v in enumerate(vals)]
    for name, mat in (("mMatrix", m), ("pMatrix", pm)):
        out += [entry % ("%s[%d][%d]" % (name, i, j), mat[i][j]) for i in range(T) for j in range(T)]
    return GO_HEADER + "\n".join(out) + "\n}\n"


def test_vectors(p, perm):
    def rand(tag, i, mod):
        return int.from_bytes(hashlib.sha512(("%s/%d" % (tag, i)).encode()).digest(), "big") % mod

    perm_inputs = [[0] * T, list(range(T)), [p - 1] * T]
    perm_inputs.append(perm(perm_inputs[1]))
    perm_inputs += [[rand("perm%d" % k, i, p) for i in range(T)] for k in range(4)]

    gl_inputs = [[], [0], [1], [GOLDILOCKS_P - 1], [1, 2], [1, 2, 3], [GOLDILOCKS_P - 1] * 9]
    gl_inputs += [list(range(n)) for n in (4, 9, 10)]
    gl_inputs += [
        [rand("gl%d" % n, i, GOLDILOCKS_P) for i in range(n)]
        for n in (1, 2, 3, 4, 5, 8, 9, 10, 12, 17, 18, 19, 27, 40, 135)
    ]

    pairs = [(0, 0), (1, 2), (p - 1, p - 1)]
    pairs += [(rand("l%d" % k, 0, p), rand("r%d" % k, 0, p)) for k in range(5)]
    pairs += [(hash_no_pad(perm, gl_inputs[-1]), hash_no_pad(perm, gl_inputs[-2]))]

    return {
        "curve": "BLS12-381",
        "modulus": str(p),
        "width": T,
        "rate": RATE,
        "full_rounds": R_F,
        "partial_rounds": R_P,
        "alpha": 5,
        "permutation": [
            {"input": [str(x) for x in i], "output": [str(x) for x in perm(i)]} for i in perm_inputs
        ],
        "hash_no_pad": [
            {
                "input": [str(x) for x in i],
                "output": str(hash_no_pad(perm, i)),
                "output_goldilocks": [str(x) for x in hash_out_to_goldilocks(hash_no_pad(perm, i))],
            }
            for i in gl_inputs
        ],
        "two_to_one": [
            {"left": str(l), "right": str(r), "output": str(perm([0, 0, l, r])[0])} for l, r in pairs
        ],
    }


def parse_reference_output(path):
    import re

    src = open(path).read()

    def block(name):
        start = src.index("pub static ref %s:" % name)
        end = src.index("pub static ref", start + 1)
        return [int(x, 16) for x in re.findall(r'from_hex\("0x([0-9a-f]+)"\)', src[start:end])]

    mds = block("MDS%d" % T)
    return block("RC%d" % T), [mds[i * T:(i + 1) * T] for i in range(T)]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", help="HorizenLabs poseidon_instance_bls12.rs to compare against")
    ap.add_argument("--constants-out", default=os.path.join(here, "poseidon_bls12381_constants.rs"))
    ap.add_argument(
        "--go-constants-out",
        default=os.path.join(here, "..", "..", "..", "gnark-plonky2-verifier", "poseidon", "bls12381_constants.go"),
    )
    ap.add_argument("--vectors-out", help="write test vectors to this JSON file")
    args = ap.parse_args()

    p = BLS12_381_R
    rc, mds = generate(p, 255, T, R_F, R_P)
    if args.reference:
        assert (rc, mds) == parse_reference_output(args.reference), "mismatch with reference script"
        print("round constants and MDS matrix match", args.reference)
    c, s, m, pm = optimize(p, T, R_F, R_P, rc, mds)

    perm = lambda st: permute_reference(p, T, R_F, R_P, rc, mds, st)
    vectors = test_vectors(p, perm)
    for v in vectors["permutation"]:
        got = permute_optimized(p, T, R_F, R_P, c, s, m, pm, [int(x) for x in v["input"]])
        assert [str(x) for x in got] == v["output"]

    with open(args.constants_out, "w") as f:
        f.write(rust_constants(c, s, m, pm))
    with open(args.go_constants_out, "w") as f:
        f.write(go_constants(c, s, m, pm))
    if args.vectors_out:
        with open(args.vectors_out, "w") as f:
            json.dump(vectors, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
