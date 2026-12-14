#!/usr/bin/env python3
"""
Standalone All-Irrep (D_3d x Z_2 and T_d x Z_2) Multi-Cluster Bundle Solver
for the 3D Spin-1/2 Pyrochlore Heisenberg Antiferromagnet.

Author: Marco Marchesi <marco@heynod.si>

Reproduces the 59-parameter (18 two-body + 41 four-body) joint zero-sum dual
optimization coupling the 18-site hexagonal Crown (1.0/site) and 16-site
Supertetrahedron Star (0.5/site), diagonalizing ALL 12 irreps of D_3d x Z_2
and ALL 10 irreps of T_d x Z_2 at every iteration so no crossing symmetry
sector can ever be missed.

Usage:
  python3 src/solve_pyrochlore_hybrid.py [--max-iters 80]
"""
import argparse
import itertools
import os
import sys
import time
from collections import defaultdict
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import eigsh

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from verify import build_pyrochlore_supercell, build_canonical_clusters_and_classes


def build_exact_nullspaces(N, d2, crown_maps, star_maps, cls2_18, cls2_16, cls4_18, cls4_16):
    """Build exact global operator-sum constraint matrices and orthonormal nullspaces."""
    n2_18, n2_16 = len(cls2_18), len(cls2_16)
    n4_18, n4_16 = len(cls4_18), len(cls4_16)

    # 2-body global constraint matrix M2 (rows = distinct lattice pairs, cols = n2_18 + n2_16)
    pair_rows = defaultdict(lambda: np.zeros(n2_18 + n2_16, dtype=np.float64))
    for ci, orb in enumerate(cls2_18):
        for cm in crown_maps:
            for (i, j) in orb:
                pair_rows[tuple(sorted((cm[i], cm[j])))][ci] += 1.0
    for ci, orb in enumerate(cls2_16):
        for sm in star_maps:
            for (i, j) in orb:
                pair_rows[tuple(sorted((sm[i], sm[j])))][n2_18 + ci] += 1.0

    # Deduplicate identical linear rows (by lattice symmetry)
    uniq2 = {}
    for (u, v), row in pair_rows.items():
        rhs = 1.0 if d2[u, v] == 2 else 0.0
        key = (tuple(np.round(row, 8)), rhs)
        uniq2[key] = (row, rhs)
    M2 = np.vstack([r for r, _ in uniq2.values()])
    b2 = np.array([rhs for _, rhs in uniq2.values()], dtype=np.float64)
    w2_0, _, rank2, _ = np.linalg.lstsq(M2, b2, rcond=None)
    assert np.max(np.abs(M2 @ w2_0 - b2)) < 1e-12
    _, s2, vt2 = np.linalg.svd(M2, full_matrices=True)
    null2 = vt2[int(np.sum(s2 > 1e-10)):]

    # 4-body global zero-sum constraint matrix M4
    op4_rows = defaultdict(lambda: np.zeros(n4_18 + n4_16, dtype=np.float64))
    for ci, orb in enumerate(cls4_18):
        for cm in crown_maps:
            for (e1, e2) in orb:
                a1, b1 = sorted((cm[e1[0]], cm[e1[1]]))
                a2, b2_ = sorted((cm[e2[0]], cm[e2[1]]))
                k4 = ((a1, b1), (a2, b2_)) if (a1, b1) < (a2, b2_) else ((a2, b2_), (a1, b1))
                op4_rows[k4][ci] += 1.0
    for ci, orb in enumerate(cls4_16):
        for sm in star_maps:
            for (e1, e2) in orb:
                a1, b1 = sorted((sm[e1[0]], sm[e1[1]]))
                a2, b2_ = sorted((sm[e2[0]], sm[e2[1]]))
                k4 = ((a1, b1), (a2, b2_)) if (a1, b1) < (a2, b2_) else ((a2, b2_), (a1, b1))
                op4_rows[k4][n4_18 + ci] += 1.0

    uniq4 = {}
    for row in op4_rows.values():
        uniq4[tuple(np.round(row, 8))] = row
    M4 = np.vstack(list(uniq4.values()))
    _, s4, vt4 = np.linalg.svd(M4, full_matrices=True)
    null4 = vt4[int(np.sum(s4 > 1e-10)):]

    print(f"Nullspaces: 2-body {null2.shape[0]} free params (of {n2_18+n2_16}), "
          f"4-body {null4.shape[0]} free params (of {n4_18+n4_16}) -> {null2.shape[0]+null4.shape[0]} total!", flush=True)
    return w2_0, null2, null4


def get_d3d_irreps(aut18):
    irreps = {k: [] for k in range(6)}
    dims = [1, 1, 1, 1, 2, 2]
    for p in aut18:
        k_rot = p[0]
        rev = 1 if ((p[1] - p[0]) % 6 == 1) else -1
        sgn_r = 1.0 if (k_rot % 2 == 0) else -1.0
        sgn_s = 1.0 if rev == 1 else -1.0
        irreps[0].append(np.array([[1.0]]))
        irreps[1].append(np.array([[sgn_s]]))
        irreps[2].append(np.array([[sgn_r]]))
        irreps[3].append(np.array([[sgn_r * sgn_s]]))
        for idx, mult in [(4, 1), (5, 2)]:
            ang = mult * k_rot * (np.pi / 3.0)
            c, s = np.cos(ang), np.sin(ang)
            R = np.array([[c, -s], [s, c]], dtype=np.float64)
            if rev == -1:
                R = R @ np.array([[1.0, 0.0], [0.0, -1.0]])
            irreps[idx].append(R)
    return irreps, dims


def get_td_irreps(aut16):
    B3 = np.array([[1, -1, 0, 0], [1, 1, -2, 0], [1, 1, 1, -3]], dtype=np.float64)
    B3 /= np.linalg.norm(B3, axis=1, keepdims=True)
    pairings = [
        frozenset({frozenset({0, 1}), frozenset({2, 3})}),
        frozenset({frozenset({0, 2}), frozenset({1, 3})}),
        frozenset({frozenset({0, 3}), frozenset({1, 2})}),
    ]
    B2 = np.array([[1, -1, 0], [1, 1, -2]], dtype=np.float64)
    B2 /= np.linalg.norm(B2, axis=1, keepdims=True)
    irreps = {k: [] for k in range(5)}
    dims = [1, 1, 2, 3, 3]
    for p in aut16:
        perm = p[:4]
        sgn = -1.0 if sum(perm[i] > perm[j] for i in range(4) for j in range(i + 1, 4)) % 2 else 1.0
        P4 = np.zeros((4, 4))
        for i in range(4): P4[perm[i], i] = 1.0
        R3 = B3 @ P4 @ B3.T
        P3 = np.zeros((3, 3))
        for j, pr in enumerate(pairings):
            img = frozenset(frozenset(perm[x] for x in pair) for pair in pr)
            P3[pairings.index(img), j] = 1.0
        R2 = B2 @ P3 @ B2.T
        irreps[0].append(np.array([[1.0]]))
        irreps[1].append(np.array([[sgn]]))
        irreps[2].append(R2)
        irreps[3].append(R3)
        irreps[4].append(sgn * R3)
    return irreps, dims


def build_sparse_irrep_bases(n_spins, aut, irreps, dims):
    states = np.array([s for s in range(1 << n_spins) if bin(s).count("1") == n_spins // 2], dtype=np.int32)
    dim = len(states)
    s2i = np.full(1 << n_spins, -1, dtype=np.int32)
    s2i[states] = np.arange(dim, dtype=np.int32)
    full_mask = (1 << n_spins) - 1
    G_ord = len(aut)
    perm_img = np.zeros((G_ord, dim), dtype=np.int32)
    for gi, p in enumerate(aut):
        new_s = np.zeros(dim, dtype=np.int32)
        for i in range(n_spins):
            new_s |= ((states >> i) & 1) << p[i]
        perm_img[gi] = s2i[new_s]
    flip_img = s2i[states ^ full_mask]
    all_img = np.vstack([perm_img, flip_img[perm_img]])
    G2_ord = 2 * G_ord
    uniq_reps = np.unique(all_img.min(axis=0))

    n_ir = len(dims)
    ir_rows = {(k, eps): [] for k in range(n_ir) for eps in (1.0, -1.0)}
    ir_cols = {(k, eps): [] for k in range(n_ir) for eps in (1.0, -1.0)}
    ir_vals = {(k, eps): [] for k in range(n_ir) for eps in (1.0, -1.0)}
    ir_cnt = {(k, eps): 0 for k in range(n_ir) for eps in (1.0, -1.0)}

    r00 = {}
    for k in range(n_ir):
        dk = dims[k]
        base = np.array([irreps[k][gi][0, 0] for gi in range(G_ord)], dtype=np.float64)
        for eps in (1.0, -1.0):
            r00[(k, eps)] = (dk / float(G2_ord)) * np.concatenate([base, eps * base])

    for rep in uniq_reps:
        members = np.unique(all_img[:, rep])
        msz = len(members)
        if msz == G2_ord:
            orb_verts = all_img[:, rep]
            for k in range(n_ir):
                dk = dims[k]
                fac = np.sqrt(dk / float(G2_ord))
                for eps in (1.0, -1.0):
                    for j in range(dk):
                        vec = np.array([irreps[k][gi][0, j] for gi in range(G_ord)], dtype=np.float64)
                        full_v = fac * np.concatenate([vec, eps * vec])
                        nz = np.abs(full_v) > 1e-14
                        col_id = ir_cnt[(k, eps)]
                        ir_cnt[(k, eps)] = col_id + 1
                        ir_rows[(k, eps)].append(orb_verts[nz])
                        ir_cols[(k, eps)].append(np.full(int(nz.sum()), col_id, dtype=np.int32))
                        ir_vals[(k, eps)].append(full_v[nz])
        else:
            loc = {int(v): i for i, v in enumerate(members)}
            lmap = np.zeros((G2_ord, msz), dtype=np.int32)
            for b in range(msz):
                imgs = all_img[:, members[b]]
                for g in range(G2_ord):
                    lmap[g, b] = loc[int(imgs[g])]
            for k in range(n_ir):
                for eps in (1.0, -1.0):
                    w = r00[(k, eps)]
                    P00 = np.zeros((msz, msz), dtype=np.float64)
                    for b in range(msz):
                        np.add.at(P00[:, b], lmap[:, b], w)
                    P00 = 0.5 * (P00 + P00.T)
                    ev, evec = np.linalg.eigh(P00)
                    keep = ev > 0.5
                    for j in range(int(keep.sum())):
                        v = evec[:, keep][:, j]
                        nz = np.abs(v) > 1e-13
                        col_id = ir_cnt[(k, eps)]
                        ir_cnt[(k, eps)] = col_id + 1
                        ir_rows[(k, eps)].append(members[nz])
                        ir_cols[(k, eps)].append(np.full(int(nz.sum()), col_id, dtype=np.int32))
                        ir_vals[(k, eps)].append(v[nz])

    bases = []
    tot_dim = 0
    for k in range(n_ir):
        dk = dims[k]
        for eps in (1.0, -1.0):
            m_r = ir_cnt[(k, eps)]
            if m_r == 0: continue
            Q = coo_matrix(
                (np.concatenate(ir_vals[(k, eps)]),
                 (np.concatenate(ir_rows[(k, eps)]), np.concatenate(ir_cols[(k, eps)]))),
                shape=(dim, m_r),
            ).tocsr()
            tot_dim += dk * m_r
            bases.append((f"ir{k}_{'+' if eps > 0 else '-'}", dk, Q))
    assert tot_dim == dim
    return bases


def build_class_op_csrs(n_spins, cls2, cls4):
    states = np.array([s for s in range(1 << n_spins) if bin(s).count("1") == n_spins // 2], dtype=np.int32)
    dim = len(states)
    s2i = np.full(1 << n_spins, -1, dtype=np.int32)
    s2i[states] = np.arange(dim, dtype=np.int32)
    ar = np.arange(dim, dtype=np.int32)

    ops2 = []
    for orb in cls2:
        diag = np.zeros(dim, dtype=np.float64)
        rs, cs, vs = [], [], []
        for (i, j) in orb:
            mask = (1 << i) | (1 << j)
            sm = states & mask
            same = (sm == 0) | (sm == mask)
            diag += np.where(same, 0.25, -0.25)
            di = np.flatnonzero(~same)
            rs.append(di); cs.append(s2i[states[di] ^ mask]); vs.append(np.full(len(di), 0.5))
        rs.append(ar); cs.append(ar); vs.append(diag)
        M = coo_matrix((np.concatenate(vs), (np.concatenate(rs), np.concatenate(cs))), shape=(dim, dim)).tocsr()
        M.sum_duplicates()
        ops2.append(M)

    ops4 = []
    for orb in cls4:
        diag = np.zeros(dim, dtype=np.float64)
        rs, cs, vs = [], [], []
        for ((i, j), (k, l)) in orb:
            ma = (1 << i) | (1 << j); mb = (1 << k) | (1 << l)
            sma = states & ma; smb = states & mb
            ea = (sma == 0) | (sma == ma); eb = (smb == 0) | (smb == mb)
            diag += np.where(ea == eb, 0.0625, -0.0625)
            i1 = np.flatnonzero(ea & (~eb))
            rs.append(i1); cs.append(s2i[states[i1] ^ mb]); vs.append(np.full(len(i1), 0.125))
            i2 = np.flatnonzero((~ea) & eb)
            rs.append(i2); cs.append(s2i[states[i2] ^ ma]); vs.append(np.full(len(i2), 0.125))
            i3 = np.flatnonzero((~ea) & (~eb))
            rs.append(i3); cs.append(s2i[states[i3] ^ ma]); vs.append(np.full(len(i3), -0.125))
            rs.append(i3); cs.append(s2i[states[i3] ^ mb]); vs.append(np.full(len(i3), -0.125))
            rs.append(i3); cs.append(s2i[states[i3] ^ ma ^ mb]); vs.append(np.full(len(i3), 0.25))
        rs.append(ar); cs.append(ar); vs.append(diag)
        M = coo_matrix((np.concatenate(vs), (np.concatenate(rs), np.concatenate(cs))), shape=(dim, dim)).tocsr()
        M.sum_duplicates()
        ops4.append(M)
    return ops2, ops4


def project_ops_to_irreps(ops2, ops4, bases):
    proj = []
    for nm, dk, Q in bases:
        Qt = Q.T.tocsr()
        p2, p4 = [], []
        for O in ops2:
            M = (Qt @ O @ Q).tocsr(); M.data[np.abs(M.data) < 1e-14] = 0.0; M.eliminate_zeros(); p2.append(M)
        for O in ops4:
            M = (Qt @ O @ Q).tocsr(); M.data[np.abs(M.data) < 1e-14] = 0.0; M.eliminate_zeros(); p4.append(M)
        proj.append((nm, dk, Q.shape[1], p2, p4))
    return proj


def eval_all_irreps(proj, w2, w4, tol=1e-11, k_per_ir=2):
    best_e, best_ir = 1e9, None
    all_cuts, ir_mins = [], []
    n2, n4 = len(w2), len(w4)
    for nm, dk, m_r, p2, p4 in proj:
        H_r = None
        for ci in range(n2):
            if abs(w2[ci]) > 1e-15:
                term = w2[ci] * p2[ci]
                H_r = term if H_r is None else (H_r + term)
        for ci in range(n4):
            if abs(w4[ci]) > 1e-15:
                term = w4[ci] * p4[ci]
                H_r = term if H_r is None else (H_r + term)
        if H_r is None:
            ir_mins.append((0.0, nm, None, None)); continue
        if m_r <= 900:
            ev, evec = np.linalg.eigh(H_r.toarray())
            ev, evec = ev[:k_per_ir], evec[:, :k_per_ir]
        else:
            ev, evec = eigsh(H_r, k=min(k_per_ir, m_r - 2), which="SA", tol=tol, ncv=min(m_r - 1, 24))
            ord_i = np.argsort(ev); ev, evec = ev[ord_i], evec[:, ord_i]
        ir_mins.append((float(ev[0]), nm, ev, evec))
        if float(ev[0]) < best_e:
            best_e, best_ir = float(ev[0]), nm

    for (e0, nm, ev, evec), (_, _, _, p2, p4) in zip(ir_mins, proj):
        if ev is None:
            if abs(e0 - best_e) < 0.08:
                all_cuts.append((0.0, nm, np.zeros(n2), np.zeros(n4)))
            continue
        for j in range(len(ev)):
            if ev[j] - best_e < 0.08:
                psi = evec[:, j]
                g2 = np.array([float(psi @ (M @ psi)) for M in p2], dtype=np.float64)
                g4 = np.array([float(psi @ (M @ psi)) for M in p4], dtype=np.float64)
                all_cuts.append((float(ev[j]), nm, g2, g4))
    return best_e, best_ir, all_cuts


def main():
    parser = argparse.ArgumentParser(description="All-irrep 59-param hybrid pyrochlore lower-bound solver")
    parser.add_argument("--max-iters", type=int, default=90, help="Maximum bundle cutting-plane iterations")
    args = parser.parse_args()

    t0 = time.time()
    N, d2, up_tets, dn_tets = build_pyrochlore_supercell(6)
    crown_maps, star_maps, cls2_18, cls2_16, cls4_18, cls4_16, _ = \
        build_canonical_clusters_and_classes(N, d2, up_tets, dn_tets)
    w2_0, null2, null4 = build_exact_nullspaces(
        N, d2, crown_maps, star_maps, cls2_18, cls2_16, cls4_18, cls4_16
    )

    ref18 = d2[np.ix_(crown_maps[0], crown_maps[0])]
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
                        p[6 + 2 * m] = 6 + 2 * tm; p[6 + 2 * m + 1] = 6 + 2 * tm + 1; break
            if np.array_equal(ref18[np.ix_(p, p)], ref18):
                aut18.append(tuple(p))

    others = [[b for b in range(4) if b != a] for a in range(4)]
    aut16 = []
    for perm in itertools.permutations(range(4)):
        p = [0] * 16
        for a in range(4): p[a] = perm[a]
        for a in range(4):
            pa = perm[a]
            for idx_b, b in enumerate(others[a]):
                p[4 + 3 * a + idx_b] = 4 + 3 * pa + others[pa].index(perm[b])
        aut16.append(tuple(p))

    print("Building exact sparse irrep bases & projecting operators...", flush=True)
    ir18, dims18 = get_d3d_irreps(aut18)
    ir16, dims16 = get_td_irreps(aut16)
    bases18 = build_sparse_irrep_bases(18, aut18, ir18, dims18)
    bases16 = build_sparse_irrep_bases(16, aut16, ir16, dims16)
    ops2_18, ops4_18 = build_class_op_csrs(18, cls2_18, cls4_18)
    ops2_16, ops4_16 = build_class_op_csrs(16, cls2_16, cls4_16)
    proj18 = project_ops_to_irreps(ops2_18, ops4_18, bases18)
    proj16 = project_ops_to_irreps(ops2_16, ops4_16, bases16)
    print(f"Setup finished in {time.time()-t0:.2f}s. Starting 59-param all-irrep bundle...", flush=True)

    n2_18, n2_16 = len(cls2_18), len(cls2_16)
    n4_18, n4_16 = len(cls4_18), len(cls4_16)
    n_tot = len(null2) + len(null4)
    B2 = np.zeros((n_tot, n2_18 + n2_16)); B2[:len(null2)] = null2
    B4 = np.zeros((n_tot, n4_18 + n4_16)); B4[len(null2):] = null4

    theta = np.zeros(n_tot)
    cuts18_a, cuts18_b, cuts16_a, cuts16_b = [], [], [], []
    best_val, best_th, tr = -1e9, theta.copy(), 0.05

    for it in range(1, args.max_iters + 1):
        w2 = w2_0 + B2.T @ theta
        w4 = B4.T @ theta
        e18, ir18_w, c18 = eval_all_irreps(proj18, w2[:n2_18], w4[:n4_18], tol=1e-11, k_per_ir=2)
        e16, ir16_w, c16 = eval_all_irreps(proj16, w2[n2_18:], w4[n4_18:], tol=1e-11, k_per_ir=2)
        val = e18 + 0.5 * e16

        for (ej, nm, g2, g4) in c18:
            cuts18_a.append(B2[:, :n2_18] @ g2 + B4[:, :n4_18] @ g4)
            cuts18_b.append(float(np.dot(w2_0[:n2_18], g2)))
        for (ej, nm, g2, g4) in c16:
            cuts16_a.append(B2[:, n2_18:] @ g2 + B4[:, n4_18:] @ g4)
            cuts16_b.append(float(np.dot(w2_0[n2_18:], g2)))

        if val > best_val:
            best_val, best_th = val, theta.copy()
            tr = min(tr * 1.25, 0.15)
        else:
            tr *= 0.65

        n18c, n16c = len(cuts18_a), len(cuts16_a)
        A18 = np.hstack([np.ones((n18c, 1)), np.zeros((n18c, 1)), -np.vstack(cuts18_a)])
        A16 = np.hstack([np.zeros((n16c, 1)), np.ones((n16c, 1)), -np.vstack(cuts16_a)])
        c_lp = np.zeros(n_tot + 2); c_lp[0] = -1.0; c_lp[1] = -0.5
        bnds = [(None, None), (None, None)] + [(best_th[k] - tr, best_th[k] + tr) for k in range(n_tot)]
        res = linprog(c_lp, A_ub=np.vstack([A18, A16]), b_ub=np.concatenate([cuts18_b, cuts16_b]),
                      bounds=bnds, method="highs")
        gap = (-res.fun - best_val) if res.success else 0.0
        print(f"  it {it:3d} ({time.time()-t0:5.1f}s) | e_GS >= {val:+.8f} "
              f"(E18={e18:+.5f}[{ir18_w}], 0.5*E16={0.5*e16:+.5f}[{ir16_w}]) | "
              f"BEST={best_val:+.8f} | gap={gap:.2e}", flush=True)
        if gap < 1e-6 and tr < 0.02:
            break
        theta = res.x[2:]

    print(f"\nConverged 59-param bound: e_GS >= {best_val:+.10f}")


if __name__ == "__main__":
    main()
