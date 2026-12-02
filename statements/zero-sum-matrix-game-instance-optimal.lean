import Mathlib

/-!
# Optimal Instance-Dependent Sample Complexity for Nash Equilibrium
# in Two-Player Zero-Sum Matrix Games

Sources:
- A. Maiti, "Open Problem: Instance-Dependent Sample Complexity of Two-Player
  Zero-Sum Matrix Games", COLT 2025 Open Problem (PMLR Vol. 291, pp. 6230–6234).
- A. Maiti, K. Jamieson, and L. J. Ratliff, "Instance-Dependent Sample Complexity
  Bounds for Zero-Sum Matrix Games", AISTATS 2023 (arXiv:2303.10565).
- A. Maiti, R. Jain, and K. Jamieson, "Pure-Strategy Nash Equilibria in Zero-Sum
  Matrix Games", AISTATS 2024 (arXiv:2310.16252).
- R. Degenne and W. M. Koolen, "Pure Exploration with Multiple Correct Answers",
  NeurIPS 2019.

Context:
Given an unknown payoff matrix `A ∈ [0, 1]^{n × m}`, a learner adaptively queries
entries `(i_t, j_t)` and observes independent `Bernoulli(A_{i_t, j_t})` rewards until a
stopping time `τ`, then outputs a strategy profile `(x̂, ŷ) ∈ Δ_n × Δ_m` whose Nash
duality gap
  `nashGap A x̂ ŷ = max_i (A ŷ)_i - min_j (x̂ᵀ A)_j`
is at most `ε` with probability at least `1 - δ` across all `A ∈ [0, 1]^{n × m}`.

The Garivier–Kaufmann / Degenne–Koolen information-theoretic characteristic time
`H_KL(A, ε)` gives the fundamental instance-dependent lower bound `Ω(H_KL(A, ε) log(1/δ))`.
While near-optimal bounds are known for pure-strategy Nash equilibria and `n × 2` games
with a unique Nash equilibrium, matching instance-dependent bounds for general `n × m`
games (`n, m ≥ 3`) with arbitrary mixed Nash support sizes or non-unique equilibria
remain open.

Open Problem (`main`): Does there exist a universal `(ε, δ)`-PAC pure-exploration
algorithm whose expected sample complexity on every `A ∈ [0, 1]^{n × m}` (`n, m ≥ 3`)
matches `H_KL(A, ε) * log(1/δ)` up to a `poly(n, m, log(1/ε))` factor?
-/

namespace MLOpen.ZeroSumMatrixGame

open Matrix

/-- A payoff matrix `A ∈ [0, 1]^{n × m}`. -/
def IsBoundedGame {n m : ℕ} (A : Matrix (Fin n) (Fin m) ℝ) : Prop :=
  ∀ i j, 0 ≤ A i j ∧ A i j ≤ 1

/-- The probability simplex `Δ_k` on `Fin k`. -/
def Simplex (k : ℕ) : Set (Fin k → ℝ) :=
  {x | (∀ i, 0 ≤ x i) ∧ ∑ i, x i = 1}

/-- The probability simplex `Δ_{n × m}` on entry pairs `Fin n × Fin m`. -/
def SimplexPair (n m : ℕ) : Set (Fin n × Fin m → ℝ) :=
  {w | (∀ p, 0 ≤ w p) ∧ ∑ p, w p = 1}

/-- Nash duality gap `max_i (A y)_i - min_j (xᵀ A)_j`. -/
def nashGap {n m : ℕ} (hn : 1 ≤ n) (hm : 1 ≤ m)
    (A : Matrix (Fin n) (Fin m) ℝ) (x : Fin n → ℝ) (y : Fin m → ℝ) : ℝ :=
  haveI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  haveI : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  Finset.sup' Finset.univ Finset.univ_nonempty (fun i => ∑ j, A i j * y j) -
  Finset.inf' Finset.univ Finset.univ_nonempty (fun j => ∑ i, x i * A i j)

/-- `(x, y)` is an `ε`-Nash equilibrium of the zero-sum matrix game `A`. -/
def IsEpsNash {n m : ℕ} (hn : 1 ≤ n) (hm : 1 ≤ m)
    (A : Matrix (Fin n) (Fin m) ℝ) (ε : ℝ) (x : Fin n → ℝ) (y : Fin m → ℝ) : Prop :=
  x ∈ Simplex n ∧ y ∈ Simplex m ∧ nashGap hn hm A x y ≤ ε

/-- A length-`t` query-observation trajectory of pairs `(i_s, j_s)` and Bernoulli
outcomes `b_s ∈ Bool`. -/
abbrev Traj (n m t : ℕ) := Fin t → (Fin n × Fin m) × Bool

/-- A randomized adaptive pure-exploration algorithm for `n × m` matrix games.
At any history `h` of length `t`, it stops with probability `stopProb h` and outputs
`output h ∈ Δ_n × Δ_m`; otherwise it queries an entry according to `queryProb h ∈ Δ_{n × m}`. -/
structure PureExpAlg (n m : ℕ) where
  stopProb : ∀ {t : ℕ}, Traj n m t → ℝ
  stopProb_nonneg : ∀ {t : ℕ} (h : Traj n m t), 0 ≤ stopProb h
  stopProb_le_one : ∀ {t : ℕ} (h : Traj n m t), stopProb h ≤ 1
  queryProb : ∀ {t : ℕ}, Traj n m t → (Fin n × Fin m → ℝ)
  queryProb_mem : ∀ {t : ℕ} (h : Traj n m t), queryProb h ∈ SimplexPair n m
  output : ∀ {t : ℕ}, Traj n m t → (Fin n → ℝ) × (Fin m → ℝ)
  output_mem : ∀ {t : ℕ} (h : Traj n m t),
    (output h).1 ∈ Simplex n ∧ (output h).2 ∈ Simplex m

/-- Likelihood of observing `b : Bool` from a `Bernoulli(p)` sample. -/
def bernProb (p : ℝ) (b : Bool) : ℝ :=
  if b then p else 1 - p

/-- Probability under payoff matrix `A` that `alg` reaches history `h` of length `t`
without having stopped prior to step `t`. -/
def reachProb {n m : ℕ} (alg : PureExpAlg n m) (A : Matrix (Fin n) (Fin m) ℝ) :
    (t : ℕ) → Traj n m t → ℝ
  | 0, _ => 1
  | t + 1, h =>
    let prev := Fin.init h
    let step := h (Fin.last t)
    reachProb alg A t prev * (1 - alg.stopProb prev) *
      alg.queryProb prev step.1 * bernProb (A step.1.1 step.1.2) step.2

/-- Probability that `alg` reaches `h` and stops at step `t`. -/
def stopAtProb {n m : ℕ} (alg : PureExpAlg n m) (A : Matrix (Fin n) (Fin m) ℝ)
    (t : ℕ) (h : Traj n m t) : ℝ :=
  reachProb alg A t h * alg.stopProb h

/-- Probability that `alg` stops at step `t` and outputs an `ε`-Nash equilibrium of `A`. -/
noncomputable def correctProbAt {n m : ℕ} (hn : 1 ≤ n) (hm : 1 ≤ m)
    (alg : PureExpAlg n m) (A : Matrix (Fin n) (Fin m) ℝ) (ε : ℝ) (t : ℕ) : ℝ := by
  classical
  exact ∑ h : Traj n m t,
    if IsEpsNash hn hm A ε (alg.output h).1 (alg.output h).2 then
      stopAtProb alg A t h
    else 0

/-- Total probability that `alg` terminates and outputs an `ε`-Nash equilibrium of `A`. -/
noncomputable def totalCorrectProb {n m : ℕ} (hn : 1 ≤ n) (hm : 1 ≤ m)
    (alg : PureExpAlg n m) (A : Matrix (Fin n) (Fin m) ℝ) (ε : ℝ) : ENNReal :=
  ∑' t : ℕ, ENNReal.ofReal (correctProbAt hn hm alg A ε t)

/-- Expected stopping time `E_A[τ] = ∑_{t=0}^∞ P_A(τ > t)` in `ℝ≥0∞`. -/
noncomputable def expectedSamples {n m : ℕ} (alg : PureExpAlg n m)
    (A : Matrix (Fin n) (Fin m) ℝ) : ENNReal :=
  ∑' t : ℕ, ENNReal.ofReal (∑ h : Traj n m t, reachProb alg A t h * (1 - alg.stopProb h))

/-- `alg` is `(ε, δ)`-PAC if it outputs an `ε`-Nash equilibrium with probability
at least `1 - δ` for every bounded game `A ∈ [0, 1]^{n × m}`. -/
def IsEpsDeltaPAC {n m : ℕ} (hn : 1 ≤ n) (hm : 1 ≤ m)
    (ε δ : ℝ) (alg : PureExpAlg n m) : Prop :=
  ∀ A : Matrix (Fin n) (Fin m) ℝ, IsBoundedGame A →
    ENNReal.ofReal (1 - δ) ≤ totalCorrectProb hn hm alg A ε

/-- Instance-optimal expected sample complexity over all `(ε, δ)`-PAC algorithms. -/
noncomputable def optSampleComplexity {n m : ℕ} (hn : 1 ≤ n) (hm : 1 ≤ m)
    (A : Matrix (Fin n) (Fin m) ℝ) (ε δ : ℝ) : ENNReal :=
  ⨅ (alg : PureExpAlg n m) (_ : IsEpsDeltaPAC hn hm ε δ alg), expectedSamples alg A

/-- Bernoulli KL divergence `kl(p, q)` in `ℝ≥0∞` for `p, q ∈ [0, 1]`. -/
noncomputable def bernKL (p q : ℝ) : ENNReal :=
  if p = 0 then
    if q = 1 then ⊤ else ENNReal.ofReal (-Real.log (1 - q))
  else if p = 1 then
    if q = 0 then ⊤ else ENNReal.ofReal (-Real.log q)
  else
    if q = 0 ∨ q = 1 then ⊤
    else ENNReal.ofReal (p * Real.log (p / q) + (1 - p) * Real.log ((1 - p) / (1 - q)))

/-- Weighted entrywise Bernoulli KL divergence `∑_{i, j} w_{i, j} kl(A_{i, j}, A'_{i, j})`. -/
noncomputable def weightedKL {n m : ℕ} (w : Fin n × Fin m → ℝ)
    (A A' : Matrix (Fin n) (Fin m) ℝ) : ENNReal :=
  ∑ p : Fin n × Fin m, ENNReal.ofReal (w p) * bernKL (A p.1 p.2) (A' p.1 p.2)

/-- Worst-case alternative KL rate for certifying `(x, y)` under allocation `w`:
`inf_{A' ∈ [0, 1]^{n × m} : (x, y) ∉ EpsNash(A', ε)} ∑_{i, j} w_{i, j} kl(A_{i, j}, A'_{i, j})`. -/
noncomputable def klRateFor {n m : ℕ} (hn : 1 ≤ n) (hm : 1 ≤ m)
    (A : Matrix (Fin n) (Fin m) ℝ) (ε : ℝ)
    (x : Fin n → ℝ) (y : Fin m → ℝ) (w : Fin n × Fin m → ℝ) : ENNReal :=
  ⨅ (A' : Matrix (Fin n) (Fin m) ℝ) (_ : IsBoundedGame A')
    (_ : ¬ IsEpsNash hn hm A' ε x y),
    weightedKL w A A'

/-- Information-theoretic characteristic time `H_KL(A, ε)` (Garivier–Kaufmann /
Degenne–Koolen / Maiti COLT 2025 saddle-point lower-bound functional):
`H_KL(A, ε)⁻¹ = sup_{(x, y) ∈ EpsNash(A, ε)} sup_{w ∈ Δ_{n × m}} klRateFor(A, ε, x, y, w)`. -/
noncomputable def H_KL {n m : ℕ} (hn : 1 ≤ n) (hm : 1 ≤ m)
    (A : Matrix (Fin n) (Fin m) ℝ) (ε : ℝ) : ENNReal :=
  (⨆ (x : Fin n → ℝ) (y : Fin m → ℝ) (_ : IsEpsNash hn hm A ε x y)
     (w : Fin n × Fin m → ℝ) (_ : w ∈ SimplexPair n m),
     klRateFor hn hm A ε x y w)⁻¹

/-- **Open Conjecture (Maiti, COLT 2025 — Instance-Optimal Sample Complexity for
Two-Player Zero-Sum Matrix Games)**:
There exist universal constants `C > 0` and `p, q : ℕ` such that for all `n, m ≥ 3`
and `ε, δ ∈ (0, 1/4)`, there exists a universal `(ε, δ)`-PAC pure-exploration algorithm
whose expected sample complexity on every payoff matrix `A ∈ [0, 1]^{n × m}` (regardless
of mixed Nash support size or non-uniqueness) is bounded by
`C * (n * m)^p * (log(1 / ε) + 1)^q * log(1 / δ) * H_KL(A, ε)`. -/
theorem main :
    ∃ C : ℝ, 0 < C ∧ ∃ p q : ℕ,
      ∀ n m : ℕ, ∀ hn : 3 ≤ n, ∀ hm : 3 ≤ m,
      ∀ ε δ : ℝ, 0 < ε → ε < 1 / 4 → 0 < δ → δ < 1 / 4 →
      ∃ alg : PureExpAlg n m,
        IsEpsDeltaPAC (by omega : 1 ≤ n) (by omega : 1 ≤ m) ε δ alg ∧
        ∀ A : Matrix (Fin n) (Fin m) ℝ, IsBoundedGame A →
          expectedSamples alg A ≤
            ENNReal.ofReal (C * ((n * m : ℝ) ^ p) * (Real.log (1 / ε) + 1) ^ q *
              Real.log (1 / δ)) *
            H_KL (by omega : 1 ≤ n) (by omega : 1 ≤ m) A ε := by
  sorry

end MLOpen.ZeroSumMatrixGame
