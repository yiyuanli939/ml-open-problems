import Mathlib

/-!
# Universal Forgetting Rate in Continual Linear Regression Under Random Task Orderings

Sources:
- I. Evron, R. Levinstein, M. Schliserman, U. Sherman, T. Koren, D. Soudry, and N. Srebro,
  "From Continual Learning to SGD and Back: Better Rates for Continual Linear Models",
  ALT 2026, arXiv:2504.04579.
- I. Evron, E. Moroshko, R. Ward, N. Srebro, and D. Soudry,
  "How Catastrophic Can Catastrophic Forgetting Be in Linear Regression?",
  COLT 2022, PMLR 178:4028–4079, arXiv:2205.09588.

Setting:
Given `T` orthogonal projection matrices `P₁, …, P_T ∈ ℝ^{d×d}` (onto task nullspaces `ker(X_m)`)
and a unit vector `w* ∈ ℝ^d` (`‖w*‖₂ ≤ 1`), continual minimum-norm linear regression along a
random task sequence `τ : Fin k → Fin T` produces residual error `e_k(τ) = P_{τ(k-1)} ⋯ P_{τ(0)} w*`.
The worst-case expected average forgetting after `k` random-with-replacement steps is
  `R_wr(k) = sup_{d, T, P, ‖w*‖ ≤ 1} (1 / T) ∑_{m} E_τ [ ‖(I - P_m) e_k(τ)‖₂² ]`.

Known (verified Dec 2026):
- Lower bound: `R_wr(k) = Ω(1 / k)` (Evron et al., COLT 2022).
- Best universal (dimension- and `T`-independent) upper bound: `R_wr(k) ≤ 2 k^{-1/4}`
  (Evron et al., ALT 2026, arXiv:2504.04579).

Open Problem (Dec 2026):
Close the polynomial exponent gap `Ω(k^{-1}) ≤ R_wr(k) ≤ O(k^{-1/4})`. In particular,
`main` states the sharp conjectured `O(1 / k)` dimension-independent upper bound (proving
`main` closes the gap at `α* = 1`; disproving `main` proves `R_wr(k) = ω(1 / k)`).
-/

namespace MLOpen.ContinualLinearForgetting

open Matrix

/-- `P ∈ ℝ^{d×d}` is an orthogonal projection matrix (`Pᵀ = P` and `P² = P`). -/
def IsOrthProj {d : ℕ} (P : Matrix (Fin d) (Fin d) ℝ) : Prop :=
  Pᵀ = P ∧ P * P = P

/-- Squared Euclidean norm on `ℝ^d`. -/
def normSq {d : ℕ} (v : Fin d → ℝ) : ℝ :=
  ∑ a : Fin d, (v a) ^ 2

/-- Sequential projection product `P_{τ(k-1)} ⋯ P_{τ(0)} w` applied to `w : ℝ^d`. -/
def applySeq {d T : ℕ} (P : Fin T → Matrix (Fin d) (Fin d) ℝ) :
    ∀ k : ℕ, (Fin k → Fin T) → (Fin d → ℝ) → (Fin d → ℝ)
  | 0, _, w => w
  | k + 1, τ, w =>
      (P (τ ⟨k, Nat.lt_succ_self k⟩)).mulVec
        (applySeq P k (fun i => τ ⟨i.1, Nat.lt_succ_of_lt i.2⟩) w)

/-- Expected average task forgetting after `k` uniform i.i.d. tasks with replacement:
`(1 / (T * T^k)) ∑_{τ : Fin k → Fin T} ∑_{m : Fin T} ‖(I - P_m) applySeq P k τ w‖₂²`. -/
noncomputable def expectedForgetting {d T : ℕ} (P : Fin T → Matrix (Fin d) (Fin d) ℝ)
    (k : ℕ) (w : Fin d → ℝ) : ℝ :=
  (∑ τ : Fin k → Fin T, ∑ m : Fin T,
      normSq (((1 : Matrix (Fin d) (Fin d) ℝ) - P m).mulVec (applySeq P k τ w)))
    / ((T : ℝ) * ((T : ℝ) ^ k))

/-- **Open Conjecture (`O(1 / k)` Universal Random-Ordering Forgetting Rate)**:
There exists a universal constant `C > 0` (independent of dimension `d`, number of tasks `T`,
and the orthogonal projections `P₁, …, P_T`) such that for every `k ≥ 1` and `‖w‖₂ ≤ 1`,
`expectedForgetting P k w ≤ C / k`. -/
theorem main :
    ∃ C : ℝ, 0 < C ∧
      ∀ d T k : ℕ, 1 ≤ d → 1 ≤ T → 1 ≤ k →
      ∀ P : Fin T → Matrix (Fin d) (Fin d) ℝ,
        (∀ m : Fin T, IsOrthProj (P m)) →
      ∀ w : Fin d → ℝ, normSq w ≤ 1 →
        expectedForgetting P k w ≤ C / (k : ℝ) := by
  sorry

end MLOpen.ContinualLinearForgetting
