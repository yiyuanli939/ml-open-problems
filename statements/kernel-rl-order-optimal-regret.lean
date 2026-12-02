import Mathlib

/-!
# Order-Optimal Regret Bounds for General Kernel-Based Episodic MDPs
# (Rough Matérn & NTK under Kernelized Bellman Completeness)

Sources:
- S. Vakili, "Open Problem: Regret Bounds for Noise-Free Kernel-Based Bandits and
  Kernel-Based Reinforcement Learning", COLT 2024 Open Problem (PMLR Vol. 247,
  arXiv:2406.15250).
- Z. Yang, C. Jin, Z. Wang, M. Wang, and M. I. Jordan, "Bridging Exploration and
  General Function Approximation in Reinforcement Learning: Provably Efficient Kernel
  and Neural Value Iterations", arXiv:2011.04622 (2020).
- Y. Hu and D. Simchi-Levi, partial Sobolev transition-density resolution
  (arXiv:2610.34045, Oct 2026).

Context:
Consider an episodic MDP of horizon `H ≥ 1` on a compact state-action domain `X = S × A`
equipped with a positive semi-definite Mercer kernel `k : X × X → ℝ` whose Mercer
eigenvalues satisfy polynomial decay `λ_j ≤ C_k (j + 1)^(-β)` (`β > 1`), implying
effective information gain `γ_T(k, λ) = Õ(T^(1/β))`. Under **kernelized Bellman
completeness** alone—for every step `h` and every measurable bounded value function
`V : S → [0, H]`, the Bellman backup `T_h V` lies in the RKHS ball of radius `B`—without
stronger optimistic-closure or Sobolev transition-density assumptions, standard covering-
number analyses yield vacuous (super-linear) regret bounds for rough Matérn kernels and
ReLU Neural Tangent Kernels.

Open Problem (`main`): For every polynomial eigendecay exponent `β > 1`, do there exist
exponents `p, q : ℕ` (and a constant `C` depending on `β, C_k, B`) and an episodic RL
algorithm (depending only on the kernel `K`, `H`, `T`, `B`, not on the unknown MDP `M`)
achieving expected regret
  `E[Regret_T] ≤ C * H^p * √(T * γ_T(k, 1)) * (log T)^q`
(which is `Õ(H^p * T^((β + 1)/(2β)))`) across all kernelized Bellman-complete episodic
MDPs?
-/

namespace MLOpen.KernelRLRegret

open Matrix MeasureTheory ProbabilityTheory

/-- A bounded positive semi-definite Mercer kernel `k` on `X = S × A` together with
its reference probability measure `ν` and `L²(ν)`-orthonormal Mercer eigenpairs
`(eigval j, eigfun j)`. -/
structure MercerKernel (S A : Type) [TopologicalSpace S] [TopologicalSpace A]
    [MeasurableSpace S] [MeasurableSpace A] where
  k : (S × A) × (S × A) → ℝ
  ν : Measure (S × A)
  ν_prob : IsProbabilityMeasure ν
  eigval : ℕ → ℝ
  eigfun : ℕ → S × A → ℝ
  eigval_nonneg : ∀ j, 0 ≤ eigval j
  eigfun_cont : ∀ j, Continuous (eigfun j)
  eigfun_orthonormal : ∀ i j,
    ∫ x, eigfun i x * eigfun j x ∂ν = if i = j then 1 else 0
  k_symm : ∀ x y, k (x, y) = k (y, x)
  k_diag_le_one : ∀ x, k (x, x) ≤ 1
  mercer_expansion : ∀ x y,
    HasSum (fun j => eigval j * eigfun j x * eigfun j y) (k (x, y))
  k_psd : ∀ (N : ℕ) (pts : Fin N → S × A),
    Matrix.PosSemidef (Matrix.of fun i j => k (pts i, pts j))

/-- Polynomial eigendecay condition `λ_j ≤ C_k * (j + 1)^(-β)`. -/
def MercerKernel.HasPolyDecay {S A : Type} [TopologicalSpace S] [TopologicalSpace A]
    [MeasurableSpace S] [MeasurableSpace A]
    (K : MercerKernel S A) (C_k β : ℝ) : Prop :=
  ∀ j : ℕ, K.eigval j ≤ C_k * ((j + 1 : ℝ) ^ (-β))

/-- Membership of `f : S × A → ℝ` in the RKHS ball of radius `B`:
`f(x) = ∑_j c_j φ_j(x)` with `‖f‖_H^2 = ∑_j c_j^2 / λ_j ≤ B^2`. -/
def InRKHSBall {S A : Type} [TopologicalSpace S] [TopologicalSpace A]
    [MeasurableSpace S] [MeasurableSpace A]
    (K : MercerKernel S A) (B : ℝ) (f : S × A → ℝ) : Prop :=
  ∃ c : ℕ → ℝ,
    (∀ j, K.eigval j = 0 → c j = 0) ∧
    (∀ x, HasSum (fun j => c j * K.eigfun j x) (f x)) ∧
    Summable (fun j => (c j) ^ 2 / K.eigval j) ∧
    ∑' j, (c j) ^ 2 / K.eigval j ≤ B ^ 2

/-- Kernel Gram matrix `K_T(i, j) = k(pts i, pts j)` for a `T`-point design. -/
def gramMatrix {S A : Type} (k : (S × A) × (S × A) → ℝ) {T : ℕ}
    (pts : Fin T → S × A) : Matrix (Fin T) (Fin T) ℝ :=
  Matrix.of fun i j => k (pts i, pts j)

/-- Maximum information gain `γ_T(k, reg) = sup_{x_1,...,x_T} (1/2) log det(I + reg⁻¹ K_T)`. -/
noncomputable def infoGain {S A : Type} (k : (S × A) × (S × A) → ℝ)
    (reg : ℝ) (T : ℕ) : ℝ :=
  sSup { v : ℝ | ∃ pts : Fin T → S × A,
    v = (1 / 2 : ℝ) * Real.log (Matrix.det (1 + reg⁻¹ • gramMatrix k pts)) }

/-- A finite-horizon episodic MDP of horizon `H` on measurable state-action spaces `(S, A)`
with Markov transition kernels `P_h` and `[0, 1]`-bounded measurable mean rewards `r_h`. -/
structure EpisodicMDP (S A : Type) [MeasurableSpace S] [MeasurableSpace A] (H : ℕ) where
  P : Fin H → ProbabilityTheory.Kernel (S × A) S
  P_markov : ∀ h, ProbabilityTheory.IsMarkovKernel (P h)
  r : Fin H → S × A → ℝ
  r_meas : ∀ h, Measurable (r h)
  r_nonneg : ∀ h x, 0 ≤ r h x
  r_le_one : ∀ h x, r h x ≤ 1

/-- Bellman backup operator `(T_h V)(s, a) = r_h(s, a) + ∫ V(s') dP_h(s' | s, a)`. -/
noncomputable def bellmanBackup {S A : Type} [MeasurableSpace S] [MeasurableSpace A]
    {H : ℕ} (M : EpisodicMDP S A H) (h : Fin H) (V : S → ℝ) : S × A → ℝ :=
  fun x => M.r h x + ∫ s', V s' ∂(M.P h x)

/-- Kernelized Bellman completeness: for every step `h` and every measurable value function
`V : S → [0, H]`, the Bellman backup `T_h V` lies in the RKHS ball of radius `B`. -/
def IsBellmanComplete {S A : Type} [TopologicalSpace S] [TopologicalSpace A]
    [MeasurableSpace S] [MeasurableSpace A] {H : ℕ}
    (K : MercerKernel S A) (B : ℝ) (M : EpisodicMDP S A H) : Prop :=
  ∀ h : Fin H, ∀ V : S → ℝ,
    Measurable V → (∀ s, 0 ≤ V s ∧ V s ≤ (H : ℝ)) →
    InRKHSBall K B (bellmanBackup M h V)

/-- A deterministic non-stationary episodic policy `π : Fin H → S → A`. -/
abbrev EpisodicPolicy (S A : Type) (H : ℕ) := Fin H → S → A

/-- Expected remaining-horizon value `V_{H - k + 1}^π(s)` computed by backward induction. -/
noncomputable def policyValueRem {S A : Type} [MeasurableSpace S] [MeasurableSpace A]
    {H : ℕ} (M : EpisodicMDP S A H) (π : EpisodicPolicy S A H) :
    (k : ℕ) → k ≤ H → S → ℝ
  | 0, _, _ => 0
  | k + 1, hk, s =>
    let h : Fin H := ⟨H - (k + 1), by omega⟩
    let a := π h s
    M.r h (s, a) + ∫ s', policyValueRem M π k (by omega) s' ∂(M.P h (s, a))

/-- Episode value `V_1^π(s₁)` under policy `π`. -/
noncomputable def policyValue {S A : Type} [MeasurableSpace S] [MeasurableSpace A]
    {H : ℕ} (M : EpisodicMDP S A H) (π : EpisodicPolicy S A H) (s : S) : ℝ :=
  policyValueRem M π H le_rfl s

/-- Optimal remaining-horizon value `V_{H - k + 1}^*(s)` computed by backward induction. -/
noncomputable def optValueRem {S A : Type} [MeasurableSpace S] [MeasurableSpace A]
    {H : ℕ} (M : EpisodicMDP S A H) : (k : ℕ) → k ≤ H → S → ℝ
  | 0, _, _ => 0
  | k + 1, hk, s =>
    let h : Fin H := ⟨H - (k + 1), by omega⟩
    ⨆ a : A, (M.r h (s, a) + ∫ s', optValueRem M k (by omega) s' ∂(M.P h (s, a)))

/-- Optimal episode value `V_1^*(s₁)`. -/
noncomputable def optValue {S A : Type} [MeasurableSpace S] [MeasurableSpace A]
    {H : ℕ} (M : EpisodicMDP S A H) (s : S) : ℝ :=
  optValueRem M H le_rfl s

/-- One episode's trajectory of `(state, action, Bernoulli reward)` tuples across `H` steps. -/
abbrev EpisodeTraj (S A : Type) (H : ℕ) := Fin H → S × A × Bool

/-- A measurable online episodic RL algorithm mapping the history of `t` completed episodes
to the policy `π_t` deployed in episode `t + 1`. -/
structure EpisodicRLAlg (S A : Type) [MeasurableSpace S] [MeasurableSpace A] (H : ℕ) where
  choosePolicy : ∀ (t : ℕ), (Fin t → EpisodeTraj S A H) → EpisodicPolicy S A H
  choosePolicy_meas : ∀ (t : ℕ) (h : Fin H),
    Measurable (fun p : (Fin t → EpisodeTraj S A H) × S => choosePolicy t p.1 h p.2)

/-- Exact expectation of a trajectory functional `F` over one episode of length `k`
executed under policy `π` in MDP `M` with `Bernoulli(r_h(s, a))` reward observations. -/
noncomputable def episodeExpect {S A : Type} [MeasurableSpace S] [MeasurableSpace A]
    {H : ℕ} (M : EpisodicMDP S A H) (π : EpisodicPolicy S A H) :
    (k : ℕ) → k ≤ H → S → ((Fin k → S × A × Bool) → ℝ) → ℝ
  | 0, _, _, F => F Fin.elim0
  | k + 1, hk, s, F =>
    let h : Fin H := ⟨H - (k + 1), by omega⟩
    let a := π h s
    let r := M.r h (s, a)
    r * (∫ s', episodeExpect M π k (by omega) s'
          (fun rest => F (Fin.cons (s, a, true) rest)) ∂(M.P h (s, a))) +
    (1 - r) * (∫ s', episodeExpect M π k (by omega) s'
          (fun rest => F (Fin.cons (s, a, false) rest)) ∂(M.P h (s, a)))

/-- Expected cumulative regret over `rem` remaining episodes starting from episode `t`
with observed history `hist`. -/
noncomputable def expectedRegretFrom {S A : Type} [MeasurableSpace S] [MeasurableSpace A]
    {H : ℕ} (M : EpisodicMDP S A H) (s₁ : S) (alg : EpisodicRLAlg S A H) :
    (rem : ℕ) → (t : ℕ) → (Fin t → EpisodeTraj S A H) → ℝ
  | 0, _, _ => 0
  | rem + 1, t, hist =>
    let π := alg.choosePolicy t hist
    (optValue M s₁ - policyValue M π s₁) +
    episodeExpect M π H le_rfl s₁ (fun τ =>
      expectedRegretFrom M s₁ alg rem (t + 1) (Fin.snoc hist τ))

/-- Exact `T`-episode expected regret `E[∑_{t=1}^T (V_1^*(s₁) - V_1^{π_t}(s₁))]`. -/
noncomputable def expectedRegret {S A : Type} [MeasurableSpace S] [MeasurableSpace A]
    {H : ℕ} (M : EpisodicMDP S A H) (s₁ : S) (alg : EpisodicRLAlg S A H) (T : ℕ) : ℝ :=
  expectedRegretFrom M s₁ alg T 0 Fin.elim0

/-- **Open Conjecture (Vakili, COLT 2024 — Order-Optimal Regret for General Kernel RL)**:
For every polynomial Mercer eigendecay exponent `β > 1`, there exist exponents `p, q : ℕ`
(and a constant `C > 0` depending only on `β, C_k, B`) such that for every compact
state-action domain `S × A`, every Mercer kernel `K` with `λ_j ≤ C_k (j + 1)^(-β)`,
and every horizon `H ≥ 1` and episode count `T ≥ 2`, there exists an episodic RL
algorithm achieving expected regret
  `E[Regret_T] ≤ C * H^p * √(T * γ_T(k, 1)) * (log T)^q`
simultaneously across all kernelized Bellman-complete episodic MDPs `M` (without
transition-density or optimistic-closure assumptions) and initial states `s₁`. -/
theorem main :
    ∀ β : ℝ, 1 < β →
    ∃ p q : ℕ,
      ∀ C_k B : ℝ, 0 < C_k → 0 < B →
      ∃ C : ℝ, 0 < C ∧
        ∀ (S A : Type)
          [TopologicalSpace S] [CompactSpace S] [MeasurableSpace S] [BorelSpace S] [Nonempty S]
          [TopologicalSpace A] [CompactSpace A] [MeasurableSpace A] [BorelSpace A] [Nonempty A],
        ∀ K : MercerKernel S A, K.HasPolyDecay C_k β →
        ∀ H T : ℕ, 1 ≤ H → 2 ≤ T →
        ∃ alg : EpisodicRLAlg S A H,
          ∀ M : EpisodicMDP S A H, IsBellmanComplete K B M →
          ∀ s₁ : S,
            expectedRegret M s₁ alg T ≤
              C * (H : ℝ) ^ p *
              Real.sqrt ((T : ℝ) * infoGain K.k 1 T) *
              (Real.log T) ^ q := by
  sorry

end MLOpen.KernelRLRegret
