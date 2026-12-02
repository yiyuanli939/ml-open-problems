import Mathlib

/-!
# Strongly Polynomial Iteration Bound for Simplex (Dantzig) Policy Iteration
# on Stochastic Discounted MDPs

Sources:
- Y. Ye, "The Simplex and Policy-Iteration Methods Are Strongly Polynomial for the
  Markov Decision Problem with a Fixed Discount Rate", Math. Oper. Res. 36 (2011).
- I. Post and Y. Ye, "The Simplex Method Is Strongly Polynomial for Deterministic
  Markov Decision Processes", Math. Oper. Res. 40 (2015).
- B. Scherrer, "Improved and Generalized Upper Bounds on the Complexity of Policy
  Iteration", Math. Oper. Res. 41 (2016).

Context:
Ye (2011) proved O(n²m / (1 - γ) · log(n / (1 - γ))) iterations for Dantzig-rule
(Simplex) Policy Iteration on finite discounted MDPs with `n` states and `m` actions
(strongly polynomial for fixed `γ`). Post and Ye (2015) proved a `γ`-independent
strongly polynomial bound for *deterministic* MDPs. Zhong and Ye (2026) established
exponential lower bounds for *Howard's* simultaneous-switch PI even on deterministic MDPs.

Open Problem: Does Dantzig-rule (Simplex) Policy Iteration terminate in `poly(n, m)`
iterations—independent of the discount factor `γ ∈ (0, 1)` and reward magnitudes `r`—on
*all* stochastic finite discounted MDPs? (Equivalently, proving `main` establishes a
strongly polynomial bound; disproving `main` constructs a super-polynomial lower-bound
family as `γ → 1⁻`.)
-/

namespace MLOpen.SimplexPIStronglyPoly

open Matrix

/-- A finite discounted Markov Decision Process with `n` states and `m` actions. -/
structure FiniteMDP (n m : ℕ) where
  P : Fin n → Fin m → Fin n → ℝ
  P_nonneg : ∀ s a s', 0 ≤ P s a s'
  P_sum_one : ∀ s a, ∑ s', P s a s' = 1
  r : Fin n → Fin m → ℝ
  γ : ℝ
  γ_pos : 0 < γ
  γ_lt_one : γ < 1

/-- Deterministic stationary policy `π : Fin n → Fin m`. -/
abbrev Policy (n m : ℕ) := Fin n → Fin m

/-- Transition matrix `P_π(s, s') = P(s, π(s), s')`. -/
def transMat {n m : ℕ} (M : FiniteMDP n m) (π : Policy n m) :
    Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun s s' => M.P s (π s) s'

/-- Reward vector `r_π(s) = r(s, π(s))`. -/
def rewardVec {n m : ℕ} (M : FiniteMDP n m) (π : Policy n m) : Fin n → ℝ :=
  fun s => M.r s (π s)

/-- Exact policy value vector `V^π = (I - γ P_π)⁻¹ r_π`. -/
noncomputable def valueVec {n m : ℕ} (M : FiniteMDP n m) (π : Policy n m) : Fin n → ℝ :=
  (1 - M.γ • transMat M π)⁻¹.mulVec (rewardVec M π)

/-- Bellman advantage (reduced cost) of taking action `a` at state `s` relative to `π`. -/
noncomputable def advantage {n m : ℕ} (M : FiniteMDP n m) (π : Policy n m)
    (s : Fin n) (a : Fin m) : ℝ :=
  M.r s a + M.γ * (∑ s', M.P s a s' * valueVec M π s') - valueVec M π s

/-- `π` is Bellman-optimal iff no state-action pair has strictly positive advantage. -/
def IsOptimal {n m : ℕ} (M : FiniteMDP n m) (π : Policy n m) : Prop :=
  ∀ s a, advantage M π s a ≤ 0

/-- One valid Dantzig-rule (Simplex) Policy Iteration transition `π ↦ π'`:
- If `π` is optimal, it remains fixed (`π' = π`).
- Otherwise, a single state `s*` and action `a*` attaining the global maximum
  advantage over all `(s, a)` is switched: `π' = Function.update π s* a*`. -/
def IsDantzigStep {n m : ℕ} (M : FiniteMDP n m) (π π' : Policy n m) : Prop :=
  (IsOptimal M π ∧ π' = π) ∨
  (¬ IsOptimal M π ∧
    ∃ sstar : Fin n, ∃ astar : Fin m,
      (∀ s a, advantage M π s a ≤ advantage M π sstar astar) ∧
      0 < advantage M π sstar astar ∧
      π' = Function.update π sstar astar)

/-- A valid trajectory of Dantzig-rule Policy Iteration starting at `π₀`. -/
def IsDantzigRun {n m : ℕ} (M : FiniteMDP n m) (π₀ : Policy n m)
    (seq : ℕ → Policy n m) : Prop :=
  seq 0 = π₀ ∧ ∀ t : ℕ, IsDantzigStep M (seq t) (seq (t + 1))

/-- **Open Conjecture (Strongly Polynomial Simplex PI for Stochastic Discounted MDPs)**:
There exist universal constants `C, p : ℕ` (independent of `γ ∈ (0, 1)` and reward
magnitudes) such that for every finite discounted MDP `(n, m, M)`, every initial
policy `π₀`, and every valid Dantzig-rule Policy Iteration run `seq`, `seq` reaches
an optimal policy within `C * (n * m + 1) ^ p` iterations. -/
theorem main :
    ∃ C p : ℕ,
      ∀ n m : ℕ, 1 ≤ n → 1 ≤ m →
      ∀ M : FiniteMDP n m,
      ∀ π₀ : Policy n m,
      ∀ seq : ℕ → Policy n m,
        IsDantzigRun M π₀ seq →
        IsOptimal M (seq (C * (n * m + 1) ^ p)) := by
  sorry

end MLOpen.SimplexPIStronglyPoly
