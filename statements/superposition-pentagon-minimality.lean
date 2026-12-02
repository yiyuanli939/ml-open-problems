import Mathlib

/-!
# Global Minimality of the Regular Pentagon in the Toy Model of Superposition (MAIS-O40)

Sources:
- N. Elhage et al., "Toy Models of Superposition", Transformer Circuits Thread (2022), arXiv:2209.10652.
- Z. Chen et al., "Dynamical versus Bayesian Phase Transitions in a Toy Model of Superposition", arXiv:2310.06301.
- M. I. Ivanitskiy, J. Jasper, E. J. King, and D. G. Mixon,
  "Towards a Mathematical Theory of Superposition", Aug 2026, arXiv:2608.27540.
- L. Levine, "Math for AI Safety: An Invitation for Mathematicians", Sept 2026, arXiv:2609.15289
  (Math-for-AI-Safety Registry problem `MAIS-O40`).

Setting:
Fix `(N, m) = (5, 2)` and sparsity `p ∈ (0, 1)`. Let `x = (x₁, …, x₅) ∈ [0, 1]⁵` have independent
coordinates `x_i = B_i U_i` with `B_i ~ Bernoulli(p)` and `U_i ~ Unif[0, 1]`. For `W ∈ ℝ^{2×5}`
(columns `w₁, …, w₅ ∈ ℝ²`) and `b ∈ ℝ⁵`, define the ReLU autoencoder population MSE loss
  `L_p(W, b) = E_x [ ‖x - ReLU(Wᵀ W x + b)‖₂² ]`.
Conditioning on the `2⁵ = 32` active-support masks `s : Fin 5 → Bool`, `L_p(W, b)` is the
exact finite weighted sum of unit-cube Lebesgue integrals over `[0, 1]⁵`:
  `L_p(W, b) = ∑_{s : Fin 5 → Bool} (∏_i (if s i then p else 1 - p)) * ∫_{u ∈ [0,1]⁵} ‖x(s,u) - ReLU(WᵀW x(s,u) + b)‖₂² du`.

Open Conjecture (`MAIS-O40`, verified Dec 2026):
There exists `p₀ ∈ (0, 1)` such that for every `p ∈ (0, p₀)`, every global minimizer `(W*, b*)`
of `L_p` has columns `w₁*, …, w₅* ∈ ℝ²` forming a regular pentagon centered at the origin:
there exist `r > 0` and a permutation `π : Equiv.Perm (Fin 5)` with
`⟨w_{π i}*, w_{π j}*⟩ = r² cos(2π (i - j) / 5)` for all `i, j : Fin 5`.
-/

namespace MLOpen.SuperpositionPentagon

open MeasureTheory

/-- Euclidean inner product on `ℝ²`. -/
def dot2 (u v : Fin 2 → ℝ) : ℝ :=
  u 0 * v 0 + u 1 * v 1

/-- Masked sparse input vector `x(s, u)_i = if s i then u i else 0`. -/
def maskedInput (s : Fin 5 → Bool) (u : Fin 5 → ℝ) : Fin 5 → ℝ :=
  fun i => if s i then u i else 0

/-- Squared reconstruction error `‖x - ReLU(Wᵀ W x + b)‖₂²` for columns `W : Fin 5 → Fin 2 → ℝ`. -/
def reconErrorSq (W : Fin 5 → Fin 2 → ℝ) (b : Fin 5 → ℝ) (x : Fin 5 → ℝ) : ℝ :=
  ∑ i : Fin 5,
    let pre : ℝ := (∑ j : Fin 5, dot2 (W i) (W j) * x j) + b i
    (x i - max 0 pre) ^ 2

/-- Probability weight of binary support mask `s` under independent `Bernoulli(p)`. -/
def maskWeight (p : ℝ) (s : Fin 5 → Bool) : ℝ :=
  ∏ i : Fin 5, if s i then p else 1 - p

/-- The unit 5-cube `[0, 1]⁵ ⊂ ℝ⁵`. -/
def unitCube5 : Set (Fin 5 → ℝ) :=
  Set.pi Set.univ (fun _ => Set.Icc (0 : ℝ) 1)

/-- Exact population MSE loss `L_p(W, b)` of the `(5, 2)` Toy Model of Superposition. -/
noncomputable def popLoss (p : ℝ) (W : Fin 5 → Fin 2 → ℝ) (b : Fin 5 → ℝ) : ℝ :=
  ∑ s : Fin 5 → Bool,
    maskWeight p s *
      ∫ u in unitCube5, reconErrorSq W b (maskedInput s u)

/-- `W : Fin 5 → Fin 2 → ℝ` forms a centered regular pentagon of positive radius `r`. -/
def IsRegularPentagon (W : Fin 5 → Fin 2 → ℝ) : Prop :=
  ∃ r : ℝ, 0 < r ∧ ∃ π : Equiv.Perm (Fin 5),
    ∀ i j : Fin 5,
      dot2 (W (π i)) (W (π j)) =
        r ^ 2 * Real.cos (2 * Real.pi * ((i.1 : ℝ) - (j.1 : ℝ)) / 5)

/-- **Conjecture (`MAIS-O40` — Regular Pentagon Global Minimality)**:
There exists `p₀ ∈ (0, 1)` such that for every `p ∈ (0, p₀)`, every global minimizer
`(W*, b*)` of `popLoss p` forms a regular pentagon centered at the origin. -/
theorem main :
    ∃ p₀ : ℝ, 0 < p₀ ∧ p₀ < 1 ∧
      ∀ p : ℝ, 0 < p → p < p₀ →
      ∀ Wst : Fin 5 → Fin 2 → ℝ, ∀ bst : Fin 5 → ℝ,
        (∀ W : Fin 5 → Fin 2 → ℝ, ∀ b : Fin 5 → ℝ, popLoss p Wst bst ≤ popLoss p W b) →
        IsRegularPentagon Wst := by
  sorry

end MLOpen.SuperpositionPentagon
