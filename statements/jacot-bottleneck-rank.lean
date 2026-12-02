import Mathlib

/-!
# Jacot's Infinite-Depth Bottleneck Rank Conjecture

Source: A. Jacot, "Implicit Bias of Large Depth Networks: a Notion of Rank for Nonlinear
Functions", ICLR 2023 (arXiv:2209.15055), and "Bottleneck Structure in Learned Features:
Low-Dimension vs Regularity Tradeoff", NeurIPS 2023.

Setting:
Let `Ω ⊂ ℝ^{d_in}` be a bounded, open, nonempty set, and let `f : ℝ^{d_in} → ℝ^{d_out}` be a
finite piecewise-linear function (FPLF): a continuous function admitting a finite cover of
`ℝ^{d_in}` by closed convex polyhedra on each of which `f` is affine.

For depth `L ≥ 1`, consider fully-connected ReLU neural networks of depth `L` (with `L - 1`
hidden layers of arbitrary finite widths, coordinatewise positively homogeneous ReLU
activation `σ(z) = max(0, z)`, and affine maps `x ↦ W_ℓ x + b_ℓ` at each layer `ℓ = 1, …, L`).
The `L₂` representation cost of `f` on `Ω` at depth `L` is
  `R_L(f; Ω) = inf { ∑_{ℓ=1}^L (‖W_ℓ‖_F² + ‖b_ℓ‖₂²) | net agrees with f on Ω }`,
valued in `ℝ≥0∞` (so that non-representability at small depths yields `⊤` rather than `0`).

The nonlinear Bottleneck Rank of `f` on `Ω` is
  `Rank_BN(f; Ω) = min { k : ℕ | ∃ FPLFs g : ℝ^{d_in} → ℝ^k, h : ℝ^k → ℝ^{d_out},
                                  ∀ x ∈ Ω, f(x) = h(g(x)) }`.

Known (Jacot, ICLR 2023):
`Rank_J(f; Ω) ≤ lim_{L → ∞} R_L(f; Ω) / L ≤ Rank_BN(f; Ω)`, where `Rank_J` is the maximum
Jacobian rank on `Ω`.

Conjecture (Jacot, ICLR 2023):
For every `d_in, d_out ≥ 1`, bounded open nonempty `Ω ⊂ ℝ^{d_in}`, and FPLF `f`,
  `lim_{L → ∞} R_L(f; Ω) / L = Rank_BN(f; Ω)`.

Modeling note: Including layer biases `b_ℓ` in both the affine maps and the `L₂` penalty
`‖W_ℓ‖_F² + ‖b_ℓ‖₂²` matches Jacot (ICLR 2023) (where "homogeneous" refers to the positive
homogeneity of ReLU) and ensures every FPLF on bounded `Ω` is representable for sufficiently
large `L` (including nonzero constant functions, which have `Rank_BN = 0`).
-/

namespace MLOpen.JacotBottleneckRank

open Filter Topology

/-- Coordinatewise ReLU activation `max 0 x`. -/
def reluVec {m : ℕ} (v : Fin m → ℝ) : Fin m → ℝ :=
  fun i => max 0 (v i)

/-- Squared Frobenius norm `‖W‖_F² = ∑_{i, j} W_{i,j}²` of a real matrix. -/
def frobNormSq {m n : ℕ} (W : Matrix (Fin m) (Fin n) ℝ) : ℝ :=
  ∑ i : Fin m, ∑ j : Fin n, (W i j) ^ 2

/-- Squared Euclidean norm `‖b‖₂² = ∑_i b_i²` of a real vector. -/
def vecNormSq {m : ℕ} (b : Fin m → ℝ) : ℝ :=
  ∑ i : Fin m, (b i) ^ 2

/-- A depth-`L` feedforward ReLU neural network from `ℝ^{d_in}` to `ℝ^{d_out}` with
arbitrary finite hidden widths and biases. Here `L ≥ 1` counts the total number of affine
layers (`L - 1` ReLU hidden layers). -/
inductive ReLUNet : ℕ → ℕ → ℕ → Type
  | linear {d_in d_out : ℕ}
      (W : Matrix (Fin d_out) (Fin d_in) ℝ) (b : Fin d_out → ℝ) :
      ReLUNet 1 d_in d_out
  | cons {L d_in w d_out : ℕ}
      (W : Matrix (Fin w) (Fin d_in) ℝ) (b : Fin w → ℝ)
      (rest : ReLUNet L w d_out) :
      ReLUNet (L + 1) d_in d_out

/-- Forward evaluation of a depth-`L` ReLU network on `ℝ^{d_in}`. -/
def ReLUNet.eval : ∀ {L d_in d_out : ℕ},
    ReLUNet L d_in d_out → (Fin d_in → ℝ) → (Fin d_out → ℝ)
  | _, _, _, .linear W b, x => W.mulVec x + b
  | _, _, _, .cons W b rest, x => rest.eval (reluVec (W.mulVec x + b))

/-- Total `L₂` weight-decay cost `∑_{ℓ=1}^L (‖W_ℓ‖_F² + ‖b_ℓ‖₂²)` of a depth-`L` ReLU network. -/
def ReLUNet.l2Cost : ∀ {L d_in d_out : ℕ}, ReLUNet L d_in d_out → ℝ
  | _, _, _, .linear W b => frobNormSq W + vecNormSq b
  | _, _, _, .cons W b rest => frobNormSq W + vecNormSq b + rest.l2Cost

/-- A closed convex polyhedron in `ℝ^d`: a finite intersection of closed half-spaces
`{ x | ⟨a_j, x⟩ ≤ b_j }`. -/
def IsClosedPolyhedron {d : ℕ} (P : Set (EuclideanSpace ℝ (Fin d))) : Prop :=
  ∃ (m : ℕ) (a : Fin m → EuclideanSpace ℝ (Fin d)) (b : Fin m → ℝ),
    P = { x | ∀ j : Fin m, inner ℝ (a j) x ≤ b j }

/-- `f` agrees with an affine map `x ↦ A x + c` on `S`. -/
def IsAffineOn {d_in d_out : ℕ}
    (S : Set (EuclideanSpace ℝ (Fin d_in)))
    (f : EuclideanSpace ℝ (Fin d_in) → EuclideanSpace ℝ (Fin d_out)) : Prop :=
  ∃ (A : EuclideanSpace ℝ (Fin d_in) →ₗ[ℝ] EuclideanSpace ℝ (Fin d_out))
    (c : EuclideanSpace ℝ (Fin d_out)),
    ∀ x ∈ S, f x = A x + c

/-- A finite piecewise-linear function (FPLF) `f : ℝ^{d_in} → ℝ^{d_out}`: continuous on
`ℝ^{d_in}` and affine on each member of a finite cover of `ℝ^{d_in}` by closed convex
polyhedra. -/
def IsFPLF {d_in d_out : ℕ}
    (f : EuclideanSpace ℝ (Fin d_in) → EuclideanSpace ℝ (Fin d_out)) : Prop :=
  Continuous f ∧
    ∃ (r : ℕ) (P : Fin r → Set (EuclideanSpace ℝ (Fin d_in))),
      (∀ i : Fin r, IsClosedPolyhedron (P i)) ∧
      (⋃ i : Fin r, P i) = Set.univ ∧
      (∀ i : Fin r, IsAffineOn (P i) f)

/-- Depth-`L` `L₂` representation cost `R_L(f; Ω)` in `ℝ≥0∞`. If no depth-`L` ReLU network
matches `f` on `Ω`, the infimum over the empty set is `⊤`. -/
noncomputable def repCost (L : ℕ) {d_in d_out : ℕ}
    (Ω : Set (EuclideanSpace ℝ (Fin d_in)))
    (f : EuclideanSpace ℝ (Fin d_in) → EuclideanSpace ℝ (Fin d_out)) : ENNReal :=
  sInf { c : ENNReal | ∃ net : ReLUNet L d_in d_out,
    (∀ x ∈ Ω, ∀ i : Fin d_out, net.eval (fun j => x j) i = f x i) ∧
    c = ENNReal.ofReal net.l2Cost }

/-- The nonlinear Bottleneck Rank `Rank_BN(f; Ω)`: the smallest intermediate dimension
`k : ℕ` such that `f` factors on `Ω` as `h ∘ g` for FPLFs `g : ℝ^{d_in} → ℝ^k` and
`h : ℝ^k → ℝ^{d_out}`. Note that for any FPLF `f`, `k = d_in` (via `g = id`, `h = f`)
always witnesses nonemptiness of the set. -/
noncomputable def bottleneckRank {d_in d_out : ℕ}
    (Ω : Set (EuclideanSpace ℝ (Fin d_in)))
    (f : EuclideanSpace ℝ (Fin d_in) → EuclideanSpace ℝ (Fin d_out)) : ℕ :=
  sInf { k : ℕ |
    ∃ (g : EuclideanSpace ℝ (Fin d_in) → EuclideanSpace ℝ (Fin k))
      (h : EuclideanSpace ℝ (Fin k) → EuclideanSpace ℝ (Fin d_out)),
      IsFPLF g ∧ IsFPLF h ∧ ∀ x ∈ Ω, f x = h (g x) }

/-- **Jacot's Infinite-Depth Bottleneck Rank Conjecture (ICLR 2023)**:
For every `d_in, d_out ≥ 1`, every bounded open nonempty set `Ω ⊂ ℝ^{d_in}`, and every
finite piecewise-linear function `f : ℝ^{d_in} → ℝ^{d_out}`, the normalized depth-`L`
`L₂` representation cost `R_L(f; Ω) / L` converges as `L → ∞` to `Rank_BN(f; Ω)`. -/
theorem main :
    ∀ d_in d_out : ℕ, 1 ≤ d_in → 1 ≤ d_out →
    ∀ Ω : Set (EuclideanSpace ℝ (Fin d_in)),
      IsOpen Ω → Bornology.IsBounded Ω → Ω.Nonempty →
    ∀ f : EuclideanSpace ℝ (Fin d_in) → EuclideanSpace ℝ (Fin d_out),
      IsFPLF f →
      Tendsto (fun L : ℕ => repCost L Ω f / (L : ENNReal))
        atTop (𝓝 (bottleneckRank Ω f : ENNReal)) := by
  sorry

end MLOpen.JacotBottleneckRank
