import Mathlib

/-!
# Projected Bellman Equation Root Uniqueness & Global ODE Convergence
# of Optimistic / Tamed Linear Q-Learning

Sources:
- P. G. Mehta and S. P. Meyn, "Projected Bellman Equation Root Uniqueness and
  Convergence of Linear Q-Learning", arXiv:2602.06146 (Feb 2026).
- S. Liu, C. Xie, and S. Zhang, "Boundedness of Linear Q-Learning with Tamed
  Gibbs Exploration", arXiv:2501.19254 (2025).
- S. P. Meyn, "Stability of Q-Learning Through Design and Optimism",
  arXiv:2307.02632 (2023).

Context:
Consider a finite discounted cost-minimization MDP `(S, A, P, c, γ)` with `n` states,
`m` actions, full-column-rank feature matrix `Φ ∈ ℝ^{(nm) × d}`, and `(ε, κ)`-tamed
Gibbs/softmax exploration policy
  `π_θ(a | s) = (1 - ε) * exp(-κ Q_θ(s, a)) / Z_θ(s) + ε / m`,
where `Q_θ = Φ θ` and `Q_min_θ(s) = min_a Q_θ(s, a)`. Under irreducibility and
`0 < ε ≤ 1`, the induced Markov chain admits a unique stationary state-action occupancy
distribution `μ_θ`, defining the mean ODE vector field of linear Q-learning:
  `θ̇ = fBar(θ) := Φᵀ D_θ (c + γ P Q_min_θ - Φ θ)`,  `D_θ = diag(μ_θ)`.

What is known vs. open:
- Meyn (2023) and Liu–Xie–Zhang (2025) established global `L²` boundedness and
  existence of at least one PBE root (`fBar(θ*) = 0`) under tamed Gibbs exploration.
- Mehta & Meyn (Feb 2026) showed via 1D counterexamples that *multiple* PBE roots can
  coexist even when `Q* ∈ col(Φ)` (so unconditional PBE root uniqueness is FALSE).
- Open Problem (`main`): When the PBE root `θ*` IS unique (under irreducibility,
  full-column-rank features, and realizability `Q* ∈ col(Φ)`), must every bounded
  trajectory of the mean ODE `θ̇ = fBar(θ)` converge to `θ*` (ruling out limit cycles
  and non-convergent attractors)?
- Companion structural threshold (`small_kappa_threshold`): In the strong-exploration
  contraction regime `γ² m < ε`, does there exist a threshold `κ₀ > 0` below which the
  PBE root is unique and globally asymptotically stable?
-/

namespace MLOpen.LinearQLearningPBE

open Matrix Filter Topology

/-- A finite discounted cost-minimization MDP with `n` states and `m` actions. -/
structure FiniteCostMDP (n m : ℕ) where
  P : Fin n → Fin m → Fin n → ℝ
  P_nonneg : ∀ s a s', 0 ≤ P s a s'
  P_sum_one : ∀ s a, ∑ s', P s a s' = 1
  c : Fin n → Fin m → ℝ
  γ : ℝ
  γ_pos : 0 < γ
  γ_lt_one : γ < 1

/-- Transition matrix under the uniform exploration policy `π(a | s) = 1 / m`.
Since every strictly positive exploration policy induces the same transition support,
irreducibility of `uniformTransMat M` is equivalent to irreducibility under every
`(ε, κ)`-tamed Gibbs policy with `0 < ε ≤ 1`. -/
noncomputable def uniformTransMat {n m : ℕ} (M : FiniteCostMDP n m) :
    Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun s s' => (∑ a : Fin m, M.P s a s') / (m : ℝ)

/-- The MDP is irreducible under strictly positive exploration policies: every state
is reachable from every other state in finitely many steps with positive probability. -/
def IsIrreducible {n m : ℕ} (M : FiniteCostMDP n m) : Prop :=
  ∀ s s' : Fin n, ∃ k : ℕ, 1 ≤ k ∧ 0 < (uniformTransMat M ^ k) s s'

/-- Minimum over actions `Q_min(s) = min_a Q(s, a)`. -/
def qMin {n m : ℕ} (hm : 1 ≤ m) (Q : Fin n × Fin m → ℝ) (s : Fin n) : ℝ :=
  haveI : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  Finset.inf' Finset.univ Finset.univ_nonempty (fun a => Q (s, a))

/-- `(ε, κ)`-tamed Gibbs/softmax exploration policy:
`π_θ(a | s) = (1 - ε) * exp(-κ * Q_θ(s, a)) / Z_θ(s) + ε / m`. -/
noncomputable def tamedGibbs {n m d : ℕ} (ε κ : ℝ)
    (Φ : Matrix (Fin n × Fin m) (Fin d) ℝ) (θ : Fin d → ℝ)
    (s : Fin n) (a : Fin m) : ℝ :=
  let Q := Φ *ᵥ θ
  let Z := ∑ a' : Fin m, Real.exp (-κ * Q (s, a'))
  (1 - ε) * (Real.exp (-κ * Q (s, a)) / Z) + ε / (m : ℝ)

/-- `μ` is a stationary state-action occupancy distribution of `M` under the
`(ε, κ)`-tamed Gibbs policy `π_θ`: `μ ≥ 0`, `∑ μ = 1`, and
`μ(s, a) = (∑_{s', a'} μ(s', a') P(s', a', s)) * π_θ(a | s)`. -/
def IsStationaryOccupancy {n m d : ℕ} (M : FiniteCostMDP n m) (ε κ : ℝ)
    (Φ : Matrix (Fin n × Fin m) (Fin d) ℝ) (θ : Fin d → ℝ)
    (μ : Fin n × Fin m → ℝ) : Prop :=
  (∀ p, 0 ≤ μ p) ∧
  (∑ p, μ p = 1) ∧
  (∀ s a, μ (s, a) =
    (∑ s' : Fin n, ∑ a' : Fin m, μ (s', a') * M.P s' a' s) *
      tamedGibbs ε κ Φ θ s a)

/-- The stationary state-action occupancy distribution `μ_θ` (uniquely determined by
Perron–Frobenius whenever `M` is irreducible and `0 < ε ≤ 1`). -/
noncomputable def stationaryOccupancy {n m d : ℕ} (M : FiniteCostMDP n m) (ε κ : ℝ)
    (Φ : Matrix (Fin n × Fin m) (Fin d) ℝ) (θ : Fin d → ℝ) :
    Fin n × Fin m → ℝ :=
  Classical.epsilon (IsStationaryOccupancy M ε κ Φ θ)

/-- State-action-to-next-state transition matrix `P_ext((s, a), s') = P(s, a, s')`. -/
def extTransMat {n m : ℕ} (M : FiniteCostMDP n m) :
    Matrix (Fin n × Fin m) (Fin n) ℝ :=
  Matrix.of fun p s' => M.P p.1 p.2 s'

/-- Flattened cost vector `c(s, a)`. -/
def costVec {n m : ℕ} (M : FiniteCostMDP n m) : Fin n × Fin m → ℝ :=
  fun p => M.c p.1 p.2

/-- Projected Bellman Equation (PBE) mean ODE vector field of linear Q-learning:
`fBar(θ) = Φᵀ D_θ (c + γ P_ext Q_min_θ - Φ θ)`. -/
noncomputable def fBar {n m d : ℕ} (M : FiniteCostMDP n m) (hm : 1 ≤ m) (ε κ : ℝ)
    (Φ : Matrix (Fin n × Fin m) (Fin d) ℝ) (θ : Fin d → ℝ) : Fin d → ℝ :=
  let μ := stationaryOccupancy M ε κ Φ θ
  let D := Matrix.diagonal μ
  let qMinVec := qMin hm (Φ *ᵥ θ)
  Φᵀ *ᵥ (D *ᵥ (costVec M + M.γ • (extTransMat M *ᵥ qMinVec) - Φ *ᵥ θ))

/-- `Qstar` satisfies the exact Bellman optimality equation for cost minimization. -/
def IsOptimalQ {n m : ℕ} (M : FiniteCostMDP n m) (hm : 1 ≤ m)
    (Qstar : Fin n × Fin m → ℝ) : Prop :=
  ∀ s a, Qstar (s, a) = M.c s a + M.γ * ∑ s' : Fin n, M.P s a s' * qMin hm Qstar s'

/-- Realizability: the exact optimal action-value function `Q*` lies in `col(Φ)`. -/
def IsRealizable {n m d : ℕ} (M : FiniteCostMDP n m) (hm : 1 ≤ m)
    (Φ : Matrix (Fin n × Fin m) (Fin d) ℝ) : Prop :=
  ∃ θstar : Fin d → ℝ, IsOptimalQ M hm (Φ *ᵥ θstar)

/-- Full column rank of the feature matrix `Φ`. -/
def HasFullColumnRank {n m d : ℕ} (Φ : Matrix (Fin n × Fin m) (Fin d) ℝ) : Prop :=
  Function.Injective Φ.mulVec

/-- `θ : ℝ → Fin d → ℝ` solves the linear Q-learning mean ODE `θ̇ = fBar(θ)` on `[0, ∞)`. -/
def IsMeanODESolution {n m d : ℕ} (M : FiniteCostMDP n m) (hm : 1 ≤ m) (ε κ : ℝ)
    (Φ : Matrix (Fin n × Fin m) (Fin d) ℝ) (θ : ℝ → Fin d → ℝ) : Prop :=
  ∀ t : ℝ, 0 ≤ t → HasDerivWithinAt θ (fBar M hm ε κ Φ (θ t)) (Set.Ici 0) t

/-- Uniform boundedness of a trajectory on `[0, ∞)`. -/
def IsBoundedTraj {d : ℕ} (θ : ℝ → Fin d → ℝ) : Prop :=
  ∃ R : ℝ, ∀ t : ℝ, 0 ≤ t → ∀ i : Fin d, |θ t i| ≤ R

/-- **Open Conjecture (Mehta & Meyn, Feb 2026 — Unique PBE Root Implies Global
Convergence / No Limit Cycles)**:
For every irreducible finite discounted MDP `M`, full-column-rank realizable feature
matrix `Φ`, and `(ε, κ)`-tamed Gibbs exploration policy (`0 < ε < 1`, `κ > 0`), if the
Projected Bellman Equation `fBar(θ) = 0` has a unique root `θ*`, then every bounded
solution of the mean ODE `θ̇ = fBar(θ)` on `[0, ∞)` converges to `θ*` as `t → ∞`. -/
theorem main :
    ∀ n m d : ℕ, 1 ≤ n → ∀ hm : 1 ≤ m, 1 ≤ d →
    ∀ M : FiniteCostMDP n m, IsIrreducible M →
    ∀ Φ : Matrix (Fin n × Fin m) (Fin d) ℝ, HasFullColumnRank Φ →
    IsRealizable M hm Φ →
    ∀ ε κ : ℝ, 0 < ε → ε < 1 → 0 < κ →
    ∀ θstar : Fin d → ℝ,
      (fBar M hm ε κ Φ θstar = 0 ∧ ∀ θ', fBar M hm ε κ Φ θ' = 0 → θ' = θstar) →
      ∀ θ : ℝ → Fin d → ℝ,
        IsMeanODESolution M hm ε κ Φ θ →
        IsBoundedTraj θ →
        Tendsto θ atTop (𝓝 θstar) := by
  sorry

/-- **Structural Threshold Conjecture (Small-`κ` Uniqueness & Global Convergence)**:
In the strong-exploration contraction regime `γ² m < ε` (ensuring uniform dissipativity
of the Bellman operator across all `θ` and `κ ≥ 0`), there exists a sharp positive
threshold `κ₀ > 0` such that for all `0 ≤ κ < κ₀`, the PBE has a unique root `θ*` and
every solution of `θ̇ = fBar(θ)` converges globally to `θ*`. -/
theorem small_kappa_threshold :
    ∀ n m d : ℕ, 1 ≤ n → ∀ hm : 1 ≤ m, 1 ≤ d →
    ∀ M : FiniteCostMDP n m, IsIrreducible M →
    ∀ Φ : Matrix (Fin n × Fin m) (Fin d) ℝ, HasFullColumnRank Φ →
    ∀ ε : ℝ, 0 < ε → ε ≤ 1 → M.γ ^ 2 * (m : ℝ) < ε →
    ∃ κ₀ : ℝ, 0 < κ₀ ∧
      ∀ κ : ℝ, 0 ≤ κ → κ < κ₀ →
        ∃ θstar : Fin d → ℝ,
          (fBar M hm ε κ Φ θstar = 0 ∧ ∀ θ', fBar M hm ε κ Φ θ' = 0 → θ' = θstar) ∧
          ∀ θ : ℝ → Fin d → ℝ,
            IsMeanODESolution M hm ε κ Φ θ →
            Tendsto θ atTop (𝓝 θstar) := by
  sorry

end MLOpen.LinearQLearningPBE
