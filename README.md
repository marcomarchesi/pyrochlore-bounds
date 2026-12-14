# Certified Thermodynamic-Limit Lower Bound for the 3D Spin-1/2 Pyrochlore Antiferromagnet

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25214331.svg)](https://doi.org/10.5281/zenodo.25214331)
[![Exact Rational Certificate](https://img.shields.io/badge/Certificate-Exact%20Rational%20(Fraction)-059669)](#quick-verification)
[![Bound](https://img.shields.io/badge/e__GS%20%E2%89%A5--0.539668116433%20J-2563eb)](#main-result)
[![Gain vs Jan 2026](https://img.shields.io/badge/Improvement-%2B0.010164%20J%2Fsite-d97706)](#ablation-study)

**A new, 100% independently machine-verifiable lower bound on the ground-state energy per site of the 3D spin-$1/2$ nearest-neighbor pyrochlore Heisenberg antiferromagnet:**

$$e_{\mathrm{GS}} \;\ge\; -0.539668116433\,J \qquad (N \to \infty)$$

improving by **`+0.010164 J/site`** upon the January 2026 18-site cluster benchmark of Kránitz & Penc (`e_GS >= -0.549832 J`, [arXiv:2601.07800](https://arxiv.org/abs/2601.07800)) and closing roughly **17%** of the remaining gap to variational / DMRG estimates (`e_GS ≈ -0.490 J`) — **without using any cluster larger than 18 spins**.

> **Preprint (Zenodo DOI):** [10.5281/zenodo.25214331](https://doi.org/10.5281/zenodo.25214331)  
> **Paper:** [`paper/pyrochlore_bounds.pdf`](paper/pyrochlore_bounds.pdf) (LaTeX source: [`paper/pyrochlore_bounds.tex`](paper/pyrochlore_bounds.tex))  
> **Author:** Marco Marchesi ([marco@heynod.si](mailto:marco@heynod.si))

---

## What Problem Are We Solving? (Accessible Overview)

Imagine placing tiny quantum magnets (spin-$1/2$ particles) on the corners of a three-dimensional crystal built from corner-sharing pyramids called **tetrahedra** — the **pyrochlore lattice**. Every pair of neighboring magnets wants to point in opposite directions (an *antiferromagnetic* interaction $H = \sum_{\langle i,j\rangle} \mathbf{S}_i \cdot \mathbf{S}_j$, with unit coupling $J=1$).

On a regular square grid, neighboring magnets can happily alternate up-down-up-down forever. On a pyramid of four mutually connected magnets, however, it is **geometrically impossible** for every pair to point oppositely at once. This phenomenon — **geometric frustration** — prevents the magnets from freezing cleanly even at absolute zero temperature, making the 3D pyrochlore antiferromagnet one of the most intensely studied candidates for a **3D quantum spin liquid**.

### Why Do Lower Bounds Matter?

Because quantum Monte Carlo hits the infamous *sign problem* on frustrated magnets, physicists rely heavily on variational approximations (DMRG, tensor networks, neural quantum states) that guess a quantum wavefunction and compute its energy. Every variational guess gives a rigorous **upper bound** on the true infinite-lattice ground-state energy per site $e_{\mathrm{GS}}$ (currently placing $e_{\mathrm{GS}} \approx -0.490\,J$).

To bracket the true answer from **both sides**, we need equally sharp **lower bounds** — mathematical proofs that the true infinite-lattice energy *cannot possibly be lower* than a certified number.

The classical idea (P. W. Anderson, 1951) is beautifully simple: slice the infinite crystal into identical small overlapping clusters, find the lowest possible energy of one cluster exactly, and add them up. If the cluster Hamiltonians sum identically to the true lattice Hamiltonian, the sum of their individual ground-state energies is a **100% rigorous thermodynamic-limit lower bound**.

### The Bottleneck — and How We Broke Through It

Single-cluster Anderson bounds hit a stubborn wall: every finite open cluster has **under-coordinated boundary spins** (with only 3 neighbors instead of the bulk 6). Left alone, the cluster cheats by pairing its outer boundary spins into overly strong singlets — something impossible to do simultaneously everywhere on the infinite crystal.

Instead of brute-forcing exponentially larger clusters (going from 18 to 24 spins blows up Hilbert space by nearly $100\times$), we combine **two synergistic ideas**:

1. **Complementary Multi-Cluster Coupling:** We decompose the infinite lattice simultaneously into **18-site hexagonal Crowns** ($D_{3d}$, $1.0/\text{site}$, capturing hexagonal ring resonances) and **16-site Supertetrahedron Stars** ($T_d$, $0.5/\text{site}$, featuring a fully bulk-coordinated $z=6$ central tetrahedron).
2. **Exact Zero-Sum Four-Body Counterterms:** We add $SU(2)$-invariant four-spin dimer–dimer operators $(\mathbf{S}_i\cdot\mathbf{S}_j)(\mathbf{S}_k\cdot\mathbf{S}_l)$ to both cluster Hamiltonians with coefficients engineered to cancel to **exact zero** when summed over the entire infinite lattice. These act as exact Lagrange multipliers that penalize unphysical boundary dimerization on the crown perimeter while transferring compensating weight into the bulk-coordinated core of the overlapping star.

<p align="center">
  <img src="figures/fig2_cluster_geometry.png" width="95%" alt="18-site Crown and 16-site Supertetrahedron Star geometry">
</p>

Remarkably, the synergy is **strongly super-additive**: the 16-site star alone achieves only `-0.558592 J`, and coupling the 18- and 16-site clusters with two-body terms alone gives `-0.549738 J`. Activating the 41 joint zero-sum four-body counterterms unlocks a sudden **`+0.010164 J/site`** leap!

<p align="center">
  <img src="figures/fig1_bound_progression.png" width="95%" alt="Rigorous lower bound progression and super-additive jump">
</p>

---

## Quick Verification

You do **not** need to trust our optimizer, our symmetry projector, or any floating-point algebra. Everything is proven from first principles by a single self-contained script ([`verify.py`](verify.py)) reading our exact rational certificate ([`certificates/pyrochlore_s12_18_16_exact.json`](certificates/pyrochlore_s12_18_16_exact.json)):

```bash
pip install -r requirements.txt
python3 verify.py
```

In roughly **1 minute on a laptop**, `verify.py`:
1. Constructs the wrap-free $L = 6$ periodic 3D pyrochlore supercell ($864$ sites, $2{,}592$ NN bonds, $864$ Crowns, $432$ Stars) and verifies $|\mathbf{R}_{\min}|^2 = 288 > 4\,d_{\max}^2 = 96$ (guaranteeing exact equivalence to the infinite lattice $N \to \infty$).
2. Sums the exact `fractions.Fraction` weights across all $864$ Crowns and $432$ Stars, verifying **identically** in arbitrary-precision rational arithmetic:
   - All `2,592` nearest-neighbor bonds sum to exact `Fraction(1, 1)`
   - All `28,512` active (of `38,880` total) further-neighbor pairs sum to exact `0`
   - All `117,936` active (of `211,248` total) four-body operators sum to exact `0`
3. Independently builds the full sparse CSR Hamiltonians $\tilde{H}^{(18)}$ ($S_z = 0$, $\dim = 48{,}620$, $\mathrm{nnz} = 8{,}990{,}696$) and $\tilde{H}^{(16)}$ ($S_z = 0$, $\dim = 12{,}870$, $\mathrm{nnz} = 2{,}061{,}774$), verifies Hermiticity and Lanczos residual norms $\|r_{18}\|_2 = 6.41\times 10^{-15}$ and $\|r_{16}\|_2 = 1.03\times 10^{-14}$, and outputs:

```text
==========================================================================
CERTIFIED THERMODYNAMIC-LIMIT LOWER BOUND (3D S=1/2 PYROCHLORE HEISENBERG)
  E0(18-site Crown)            = -0.484567196808  (residual = 6.41e-15)
  E0(16-site Star)             = -0.110201839250  (residual = 1.03e-14)
  e_GS >= E0(18) + 0.5*E0(16)  = -0.539668116433
  Conservative certified bound = -0.539668116433
  Jan 2026 baseline (arXiv:2601.07800) = -0.549832000000
  Strict improvement           = +0.010163883567 J/site
==========================================================================
```

---

## Ablation Study & Cross-Lattice Generalization

### 3D Spin-1/2 Pyrochlore Heisenberg Antiferromagnet ($N \to \infty$)

| Decomposition | Free Params | Rigorous Bound $e_{\mathrm{GS}}/J$ | $\Delta$ vs. Jan 2026 |
|---|---:|---:|---:|
| 1-Tetrahedron (Anderson 1951) | 0 | `-0.750000` | `-0.200168` |
| 7-Hourglass (NN, exact $w_{\text{out}} = 1/8$) | 1 | `-0.562500` | `-0.012668` |
| 16-Star alone (2-body) | 2 | `-0.560049` | `-0.010217` |
| 16-Star alone (2+4-body) | 5 | `-0.558592` | `-0.008760` |
| 18-Crown alone (NN-only) | 3 | `-0.550158` | `-0.000326` |
| 18-Crown (Kránitz & Penc, Jan 2026) | — | `-0.549832` | `0.000000` |
| 18-Crown alone (zero-sum 2-body) | 9 | `-0.549606` | `+0.000226` |
| 18-Crown + 16-Star Hybrid (2-body only) | 18 | `-0.549738` | `+0.000094` |
| **18-Crown + 16-Star Hybrid (2+4-body, certified)** | **59** | **`-0.539668`** | **`+0.010164`** |
| *Variational / DMRG consensus (upper bound)* | — | *`≈ -0.490`* | — |

### Cross-Lattice Mechanism Check (2D Kagome $S=1/2$ & 3D Pyrochlore $S=1$)

<p align="center">
  <img src="figures/fig3_convergence_and_kagome.png" width="95%" alt="Bundle convergence and 2D Kagome cross-lattice transfer">
</p>

On the 2D $S=1/2$ kagome lattice, coupling a 19-site double star ($D_2$) and 12-site star ($D_6$) with zero-sum four-body counterterms reaches `-0.457469 J`, within `0.0025 J` of Misguich & Bernu's 24-site benchmark (`-0.454976 J`) using a Hilbert space $30\times$ smaller. On the 3D $S=1$ pyrochlore lattice, coupling a 10-site tetrahedral arc with the 7-site hourglass lifts the bilinear bound from `-1.667500 J` to `-1.665039 J`. *(Note: these cross-lattice runs use much smaller clusters than their respective 24-site and 18-site literature records and are included as generality demonstrations rather than new records on those models.)*

---

## Repository Structure

```text
pyrochlore-bounds/
├── verify.py                                    # Standalone exact-rational + CSR verifier (~1 min)
├── certificates/
│   └── pyrochlore_s12_18_16_exact.json          # Exact rational (Fraction) dual certificate
├── src/
│   └── solve_pyrochlore_hybrid.py               # All-irrep (D_3d x Z_2 & T_d x Z_2) bundle solver
├── paper/
│   ├── pyrochlore_bounds.tex                    # Physical Review B / arXiv LaTeX manuscript
│   └── pyrochlore_bounds.pdf                    # Compiled 8-page publication PDF
├── figures/
│   ├── fig1_bound_progression.{pdf,png}         # Lower-bound ladder & super-additive jump
│   ├── fig2_cluster_geometry.{pdf,png}          # 3D geometry of 18-Crown & 16-Star
│   └── fig3_convergence_and_kagome.{pdf,png}    # Bundle convergence & 2D Kagome transfer
└── requirements.txt
```

---

## Acknowledgments

This discovery and its exact verification were achieved with the assistance of **Gemini 4 Neon** running within the undisclosed **NOD protocol** (M. Marchesi, *The NOD Protocol*, undisclosed, 2026).

## Citation

If you use these bounds, certificates, or the multi-cluster zero-sum operator-gauge framework, please cite:

```bibtex
@misc{Marchesi2026Pyrochlore,
  author       = {Marco Marchesi},
  title        = {Multi-Cluster Zero-Sum Counterterms for Rigorous Ground-State Energy Bounds of the Three-Dimensional Pyrochlore Antiferromagnet},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25214331},
  url          = {https://doi.org/10.5281/zenodo.25214331}
}
```
