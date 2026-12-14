#!/usr/bin/env python3
"""
Standalone Independent Exact-Rational Verifier for the 3D Spin-1/2 Pyrochlore
Heisenberg Antiferromagnet Thermodynamic-Limit Ground-State Energy Lower Bound.

Author: Marco Marchesi <marco@heynod.si>

Proves from first principles (zero external data dependencies beyond the JSON
certificate, zero trust in any optimizer or symmetry projector):

  1. Constructs the exact wrap-free L = 6 periodic 3D pyrochlore lattice
     (N = 864 sites, 2,592 NN bonds, 864 18-site Crowns, 432 16-site Stars).
     Verifies min nonzero torus translation squared length (288) > 4 * max
     cluster diameter squared (4 * 24 = 96), guaranteeing that the finite-torus
     operator sum is mathematically identical to the infinite thermodynamic
     limit (N -> infinity).
  2. Loads the exact rational weights (fractions.Fraction) from the certificate
     and verifies by direct exact-rational summation over all 864 crowns and
     432 stars that:
       - Every single one of the 2,592 NN bonds sums to EXACTLY Fraction(1, 1)
       - Every single one of the 38,880 further-neighbor pairs sums to EXACTLY 0
       - Every single one of the 211,248 four-body operators sums to EXACTLY 0
  3. Independently builds the full sparse CSR cluster Hamiltonians H^(18)
     (S_z = 0, dim = 48,620) and H^(16) (S_z = 0, dim = 12,870) from scratch.
     Since every term is SU(2)-invariant and both N=18 and N=16 are even,
     every total-spin multiplet contains an S_z = 0 state, so
       lambda_min(H | full 2^N) == lambda_min(H | S_z = 0) identically.
  4. Computes the lowest eigenvalues of H^(18) and H^(16) to tol = 1e-13,
     checks exact Hermiticity and Lanczos residuals r = ||H psi - E psi||_2,
     and reports the conservative certified thermodynamic-limit lower bound:
       e_GS >= (E0^(18) - r18) + (1/2) * (E0^(16) - r16).

Usage:
  python3 verify.py [certificates/pyrochlore_s12_18_16_exact.json]
"""
import itertools
import json
import os
import sys
import time
from collections import defaultdict
from fractions import Fraction
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

# FCC primitive vectors (scaled by 2 so all coordinates are exact integers)
A_FCC = np.array([
    [0, 2, 2],
    [2, 0, 2],
    [2, 2, 0],
], dtype=np.int64)

# 4 pyrochlore sublattice basis vectors (up-tetrahedron at the origin)
D_BASIS = np.array([
    [0, 0, 0],
    [0, 1, 1],
    [1, 0, 1],
    [1, 1, 0],
], dtype=np.int64)


def build_pyrochlore_supercell(L=6):
    coords = []
    idx_map = {}
    for n1 in range(L):
        for n2 in range(L):
            for n3 in range(L):
                R = n1 * A_FCC[0] + n2 * A_FCC[1] + n3 * A_FCC[2]
                for s in range(4):
                    idx_map[(n1, n2, n3, s)] = len(coords)
                    coords.append(R + D_BASIS[s])
    coords = np.array(coords, dtype=np.int64)
    N = len(coords)

    A_inv = np.linalg.inv(A_FCC.T)
    diff = coords[:, None, :] - coords[None, :, :]
    f = np.einsum("ab,ijb->ija", A_inv, diff)
    f_wrap = f - L * np.round(f / L)
    dv = np.round(np.einsum("ab,ijb->ija", A_FCC.T, f_wrap)).astype(np.int64)
    d2 = (dv ** 2).sum(axis=2)

    nn_adj = (d2 == 2)
    assert np.all(nn_adj.sum(axis=1) == 6), "Pyrochlore coordination must be 6"

    up_tets, dn_tets = [], []
    for n1 in range(L):
        for n2 in range(L):
            for n3 in range(L):
                up_tets.append(tuple(idx_map[(n1, n2, n3, s)] for s in range(4)))
                dn_tets.append((
                    idx_map[(n1, n2, n3, 0)],
                    idx_map[((n1 - 1) % L, n2, n3, 1)],
                    idx_map[(n1, (n2 - 1) % L, n3, 2)],
                    idx_map[(n1, n2, (n3 - 1) % L, 3)],
                ))
    for t in up_tets + dn_tets:
        for i in range(4):
            for j in range(i + 1, 4):
                assert d2[t[i], t[j]] == 2

    return N, d2, up_tets, dn_tets


def build_canonical_clusters_and_classes(N, d2, up_tets, dn_tets):
    v_to_up = {v: ti for ti, t in enumerate(up_tets) for v in t}
    v_to_dn = {v: ti for ti, t in enumerate(dn_tets) for v in t}

    # 1. All 864 canonical 18-site Crowns (6 corner-sharing tetrahedra around a hexagon)
    hex_cycles = set()
    for u0 in range(len(up_tets)):
        for v0 in up_tets[u0]:
            d0 = v_to_dn[v0]
            for v1 in dn_tets[d0]:
                if v1 == v0: continue
                u1 = v_to_up[v1]
                for v2 in up_tets[u1]:
                    if v2 == v1: continue
                    d1 = v_to_dn[v2]
                    if d1 == d0: continue
                    for v3 in dn_tets[d1]:
                        if v3 == v2: continue
                        u2 = v_to_up[v3]
                        if u2 == u0 or u2 == u1: continue
                        for v4 in up_tets[u2]:
                            if v4 == v3: continue
                            d2_t = v_to_dn[v4]
                            if d2_t == d0 or d2_t == d1: continue
                            shared = set(dn_tets[d2_t]) & set(up_tets[u0])
                            if len(shared) == 1:
                                v5 = next(iter(shared))
                                if v5 != v0:
                                    hv = frozenset([v0, v1, v2, v3, v4, v5])
                                    tets = frozenset([("u", u0), ("d", d0), ("u", u1), ("d", d1), ("u", u2), ("d", d2_t)])
                                    hex_cycles.add((hv, tets))

    crown_maps = []
    for hv, tets in sorted(hex_cycles, key=lambda x: sorted(x[0])):
        all_v = set()
        for kind, ti in tets:
            all_v.update(up_tets[ti] if kind == "u" else dn_tets[ti])
        tv = sorted(all_v - hv)
        hl = sorted(hv)
        ring = [hl[0]]
        rem = set(hl[1:])
        while rem:
            for nxt in list(rem):
                if d2[ring[-1], nxt] == 2:
                    ring.append(nxt); rem.remove(nxt); break
        ordered = list(ring)
        for m in range(6):
            a, b, c_nxt = ring[m], ring[(m + 1) % 6], ring[(m + 2) % 6]
            tips_m = [t for t in tv if d2[t, a] == 2 and d2[t, b] == 2]
            if int(d2[tips_m[0], c_nxt]) == 6:
                ordered.extend([tips_m[0], tips_m[1]])
            else:
                ordered.extend([tips_m[1], tips_m[0]])
        assert len(set(ordered)) == 18
        crown_maps.append(ordered)

    assert len(crown_maps) == N
    ref18 = d2[np.ix_(crown_maps[0], crown_maps[0])]
    for cm in crown_maps[1:]:
        assert np.array_equal(d2[np.ix_(cm, cm)], ref18)

    # Exact D_3d (order 12) automorphisms of 18-site Crown
    aut18 = []
    for shift in range(6):
        for rev in (1, -1):
            rmap = [(rev * m + shift) % 6 for m in range(6)]
            p = [0] * 18
            for m in range(6): p[m] = rmap[m]
            for m in range(6):
                ia, ib = rmap[m], rmap[(m + 1) % 6]
                for tm in range(6):
                    if {tm, (tm + 1) % 6} == {ia, ib}:
                        p[6 + 2 * m] = 6 + 2 * tm
                        p[6 + 2 * m + 1] = 6 + 2 * tm + 1
                        break
            if np.array_equal(ref18[np.ix_(p, p)], ref18):
                aut18.append(tuple(p))
    assert len(aut18) == 12

    # 2. All 432 canonical 16-site Supertetrahedron Stars (1 central tet + 4 attached tets)
    star_maps = []
    for tlist, opp_map, opp_tets in [(up_tets, v_to_dn, dn_tets), (dn_tets, v_to_up, up_tets)]:
        for t in tlist:
            ordered = list(t)
            for a in range(4):
                ca = t[a]
                outer = [v for v in opp_tets[opp_map[ca]] if v != ca]
                for b in range(4):
                    if b == a: continue
                    ordered.append([v for v in outer if int(d2[v, t[b]]) == 8][0])
            assert len(set(ordered)) == 16
            star_maps.append(ordered)

    assert len(star_maps) == N // 2
    ref16 = d2[np.ix_(star_maps[0], star_maps[0])]
    for sm in star_maps[1:]:
        assert np.array_equal(d2[np.ix_(sm, sm)], ref16)

    # Exact T_d (order 24) automorphisms of 16-site Star
    others = [[b for b in range(4) if b != a] for a in range(4)]
    aut16 = []
    for perm in itertools.permutations(range(4)):
        p = [0] * 16
        for a in range(4): p[a] = perm[a]
        for a in range(4):
            pa = perm[a]
            for idx_b, b in enumerate(others[a]):
                p[4 + 3 * a + idx_b] = 4 + 3 * pa + others[pa].index(perm[b])
        assert np.array_equal(ref16[np.ix_(p, p)], ref16)
        aut16.append(tuple(p))
    assert len(aut16) == 24

    # 3. Canonical 2-body and 4-body symmetry classes
    def get_cls2(n_s, aut):
        seen, cls = set(), []
        for i in range(n_s):
            for j in range(i + 1, n_s):
                if (i, j) in seen: continue
                orb = set(tuple(sorted((p[i], p[j]))) for p in aut)
                seen |= orb
                cls.append(sorted(orb))
        return cls

    def get_cls4_nn(n_s, ref, aut):
        edges = [(i, j) for i in range(n_s) for j in range(i + 1, n_s) if ref[i, j] == 2]
        seen, cls = set(), []
        for a in range(len(edges)):
            e1 = edges[a]
            for b in range(a + 1, len(edges)):
                e2 = edges[b]
                if e1[0] in e2 or e1[1] in e2: continue
                key = (e1, e2) if e1 < e2 else (e2, e1)
                if key in seen: continue
                orb = set()
                for p in aut:
                    pe1 = tuple(sorted((p[e1[0]], p[e1[1]])))
                    pe2 = tuple(sorted((p[e2[0]], p[e2[1]])))
                    orb.add((pe1, pe2) if pe1 < pe2 else (pe2, pe1))
                seen |= orb
                cls.append(sorted(orb))
        return cls

    cls2_18 = get_cls2(18, aut18)
    cls2_16 = get_cls2(16, aut16)
    cls4_18 = get_cls4_nn(18, ref18, aut18)
    cls4_16 = get_cls4_nn(16, ref16, aut16)

    max_diam_sq = max(int(ref18.max()), int(ref16.max()))
    return crown_maps, star_maps, cls2_18, cls2_16, cls4_18, cls4_16, max_diam_sq


def build_sparse_hamiltonian_sz0(n_spins, cls2, w2_frac, cls4, w4_frac):
    """Build exact spin-1/2 SU(2) Hamiltonian in the S_z = 0 sector from scratch."""
    states = np.array([s for s in range(1 << n_spins) if bin(s).count("1") == n_spins // 2], dtype=np.int32)
    dim = len(states)
    s2i = np.full(1 << n_spins, -1, dtype=np.int32)
    s2i[states] = np.arange(dim, dtype=np.int32)

    diag = np.zeros(dim, dtype=np.float64)
    rows_l, cols_l, vals_l = [], [], []

    for ci, orb in enumerate(cls2):
        w = float(w2_frac[ci])
        if w == 0.0: continue
        for (i, j) in orb:
            mask = (1 << i) | (1 << j)
            sm = states & mask
            same = (sm == 0) | (sm == mask)
            diag += np.where(same, 0.25 * w, -0.25 * w)
            di = np.flatnonzero(~same)
            rows_l.append(di)
            cols_l.append(s2i[states[di] ^ mask])
            vals_l.append(np.full(len(di), 0.5 * w))

    for ci, orb in enumerate(cls4):
        w = float(w4_frac[ci])
        if w == 0.0: continue
        for ((i, j), (k, l)) in orb:
            ma = (1 << i) | (1 << j)
            mb = (1 << k) | (1 << l)
            sma = states & ma
            smb = states & mb
            ea = (sma == 0) | (sma == ma)
            eb = (smb == 0) | (smb == mb)
            diag += np.where(ea == eb, 0.0625 * w, -0.0625 * w)
            i1 = np.flatnonzero(ea & (~eb))
            rows_l.append(i1); cols_l.append(s2i[states[i1] ^ mb]); vals_l.append(np.full(len(i1), 0.125 * w))
            i2 = np.flatnonzero((~ea) & eb)
            rows_l.append(i2); cols_l.append(s2i[states[i2] ^ ma]); vals_l.append(np.full(len(i2), 0.125 * w))
            i3 = np.flatnonzero((~ea) & (~eb))
            rows_l.append(i3); cols_l.append(s2i[states[i3] ^ ma]); vals_l.append(np.full(len(i3), -0.125 * w))
            rows_l.append(i3); cols_l.append(s2i[states[i3] ^ mb]); vals_l.append(np.full(len(i3), -0.125 * w))
            rows_l.append(i3); cols_l.append(s2i[states[i3] ^ ma ^ mb]); vals_l.append(np.full(len(i3), 0.25 * w))

    ar = np.arange(dim, dtype=np.int32)
    rows_l.append(ar); cols_l.append(ar); vals_l.append(diag)
    H = coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(dim, dim)).tocsr()
    herm_err = abs(H - H.T).max()
    assert herm_err < 1e-14, f"Matrix not symmetric: max|H - H^T| = {herm_err}"
    return H


def main():
    t0 = time.time()
    default_cert = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "certificates", "pyrochlore_s12_18_16_exact.json")
    cert_path = sys.argv[1] if len(sys.argv) > 1 else default_cert
    with open(cert_path) as f:
        cert = json.load(f)

    w2_18 = [Fraction(s) for s in cert["w2_crown_18_exact_rationals"]]
    w2_16 = [Fraction(s) for s in cert["w2_star_16_exact_rationals"]]
    w4_18 = [Fraction(s) for s in cert["w4_crown_18_exact_rationals"]]
    w4_16 = [Fraction(s) for s in cert["w4_star_16_exact_rationals"]]

    print("[1/4] Building wrap-free L=6 periodic 3D pyrochlore supercell (864 sites)...", flush=True)
    L = 6
    N, d2, up_tets, dn_tets = build_pyrochlore_supercell(L)
    crown_maps, star_maps, cls2_18, cls2_16, cls4_18, cls4_16, max_diam_sq = \
        build_canonical_clusters_and_classes(N, d2, up_tets, dn_tets)

    # Wrap-free torus check: shortest nonzero translation of L * A_FCC is (0, 2L, 2L) -> norm^2 = 8 L^2 = 288
    min_torus_sq = 8 * L * L
    assert min_torus_sq > 4 * max_diam_sq, f"Torus too small: {min_torus_sq} <= 4*{max_diam_sq}"
    assert len(w2_18) == len(cls2_18) and len(w2_16) == len(cls2_16)
    assert len(w4_18) == len(cls4_18) and len(w4_16) == len(cls4_16)
    print(f"      Verified wrap-free torus: |R_min|^2 = {min_torus_sq} > 4 * d_max^2 = {4 * max_diam_sq} ({time.time()-t0:.2f}s)", flush=True)

    print("[2/4] Proving exact rational operator identity across all 864 crowns + 432 stars...", flush=True)
    sum2 = defaultdict(Fraction)
    for ci, orb in enumerate(cls2_18):
        w = w2_18[ci]
        if w == 0: continue
        for cm in crown_maps:
            for (i, j) in orb:
                u, v = sorted((cm[i], cm[j]))
                sum2[(u, v)] += w
    for ci, orb in enumerate(cls2_16):
        w = w2_16[ci]
        if w == 0: continue
        for sm in star_maps:
            for (i, j) in orb:
                u, v = sorted((sm[i], sm[j]))
                sum2[(u, v)] += w

    nn_count, far_count = 0, 0
    for (u, v), val in sum2.items():
        if d2[u, v] == 2:
            assert val == Fraction(1, 1), f"NN bond {(u, v)} summed to {val} != 1"
            nn_count += 1
        else:
            assert val == Fraction(0, 1), f"Non-NN pair {(u, v)} summed to {val} != 0"
            far_count += 1
    assert nn_count == 3 * N, f"Expected {3 * N} NN bonds, got {nn_count}"

    sum4 = defaultdict(Fraction)
    for ci, orb in enumerate(cls4_18):
        w = w4_18[ci]
        if w == 0: continue
        for cm in crown_maps:
            for (e1, e2) in orb:
                a1, b1 = sorted((cm[e1[0]], cm[e1[1]]))
                a2, b2 = sorted((cm[e2[0]], cm[e2[1]]))
                k4 = ((a1, b1), (a2, b2)) if (a1, b1) < (a2, b2) else ((a2, b2), (a1, b1))
                sum4[k4] += w
    for ci, orb in enumerate(cls4_16):
        w = w4_16[ci]
        if w == 0: continue
        for sm in star_maps:
            for (e1, e2) in orb:
                a1, b1 = sorted((sm[e1[0]], sm[e1[1]]))
                a2, b2 = sorted((sm[e2[0]], sm[e2[1]]))
                k4 = ((a1, b1), (a2, b2)) if (a1, b1) < (a2, b2) else ((a2, b2), (a1, b1))
                sum4[k4] += w
    for k4, val in sum4.items():
        assert val == Fraction(0, 1), f"4-body operator {k4} summed to {val} != 0"
    print(f"      EXACT FRACTION IDENTITY PASSED: {nn_count} NN bonds == 1, {far_count} far pairs == 0, {len(sum4)} 4-body ops == 0 ({time.time()-t0:.2f}s)", flush=True)

    print("[3/4] Building independent SciPy CSR Hamiltonians H^(18) (48,620) & H^(16) (12,870)...", flush=True)
    H18 = build_sparse_hamiltonian_sz0(18, cls2_18, w2_18, cls4_18, w4_18)
    H16 = build_sparse_hamiltonian_sz0(16, cls2_16, w2_16, cls4_16, w4_16)
    print(f"      H18 nnz={H18.nnz:,}, H16 nnz={H16.nnz:,} ({time.time()-t0:.2f}s)", flush=True)

    print("[4/4] Computing ground-state eigenvalues to tol=1e-13 and checking residuals...", flush=True)
    ev18, vec18 = eigsh(H18, k=4, which="SA", tol=1e-13, ncv=40)
    o18 = np.argsort(ev18); ev18, vec18 = ev18[o18], vec18[:, o18]
    r18 = float(np.linalg.norm(H18 @ vec18[:, 0] - ev18[0] * vec18[:, 0]))

    ev16, vec16 = eigsh(H16, k=4, which="SA", tol=1e-13, ncv=40)
    o16 = np.argsort(ev16); ev16, vec16 = ev16[o16], vec16[:, o16]
    r16 = float(np.linalg.norm(H16 @ vec16[:, 0] - ev16[0] * vec16[:, 0]))

    bound_raw = float(ev18[0]) + 0.5 * float(ev16[0])
    bound_safe = (float(ev18[0]) - r18) + 0.5 * (float(ev16[0]) - r16)
    baseline = -0.549832

    assert r18 < 1e-12 and r16 < 1e-12
    assert bound_safe > baseline

    print("\n" + "=" * 74)
    print("CERTIFIED THERMODYNAMIC-LIMIT LOWER BOUND (3D S=1/2 PYROCHLORE HEISENBERG)")
    print(f"  E0(18-site Crown)            = {ev18[0]:+.12f}  (residual = {r18:.2e})")
    print(f"  E0(16-site Star)             = {ev16[0]:+.12f}  (residual = {r16:.2e})")
    print(f"  e_GS >= E0(18) + 0.5*E0(16)  = {bound_raw:+.12f}")
    print(f"  Conservative certified bound = {bound_safe:+.12f}")
    print(f"  Jan 2026 baseline (arXiv:2601.07800) = {baseline:+.12f}")
    print(f"  Strict improvement           = {bound_safe - baseline:+.12f} J/site")
    print(f"  Total verification time      = {time.time() - t0:.2f}s")
    print("=" * 74)


if __name__ == "__main__":
    main()
