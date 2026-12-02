import Mathlib

/-!
# Exact Minimax Regret Complexity of Joint Differential Privacy
# in Linear Contextual Bandits

Sources:
- A. Azize and D. Basu, "Open Problem: What is the Complexity of Joint Differential
  Privacy in Linear Contextual Bandits?", COLT 2024 Open Problem (PMLR Vol. 247,
  pp. 5306–5311).
- R. Shariff and O. Sheffet, "Differentially Private Contextual Linear Bandits",
  NeurIPS 2018.

Context:
Consider `T`-round `d`-dimensional `K`-arm adversarial-context linear contextual bandits:
an unknown parameter `θ* ∈ ℝ^d` satisfies `‖θ*‖₂ ≤ 1`, at each round `t` an oblivious
adversary presents context vectors `c_{t, a} ∈ ℝ^d` with `‖c_{t, a}‖₂ ≤ 1` and
`⟨θ*, c_{t, a}⟩ ∈ [0, 1]`, the learner selects `a_t ∈ Fin K`, and observes a
`Bernoulli(⟨θ*, c_{t, a_t}⟩)` reward.

Under exact `(ε, δ)`-Joint Differential Privacy (JDP)—any two user-data sequences
`U, U'` (each user `t` holding their context set `c_t` and potential reward outcomes)
differing only at round `t₀` induce distributions over all OTHER rounds' actions
`(a_t)_{t ≠ t₀}` satisfying `P(M_{-t₀}(U) ∈ E) ≤ e^ε P(M_{-t₀}(U') ∈ E) + δ` for
every event `E`—the known minimax regret bounds are:
  `Ω(√(d T log K) + d / (ε + δ)) ≤ R^JDP(T, d, K, ε, δ) ≤ O(d √T log T + d^{3/4} √(T log(1/δ) / ε))`.

Open Problem (`main`): Does there exist an `(ε, δ)`-JDP algorithm achieving *additive*
privacy cost `Õ(poly(d, log K) √T + poly(d, log(1/δ)) / ε)` across all adversarial
context sequences? Proving `main` establishes that privacy is asymptotically additive;
refuting `main` (e.g., via an `Ω(d^{c₁} √(T / ε))` lower bound) proves an unavoidable
multiplicative privacy penalty.
-/

namespace MLOpen.JDPLinearBandits

/-- Euclidean inner product on `ℝ^d`. -/
def inner {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm `‖u‖₂²` on `ℝ^d`. -/
def normSq {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, (u i) ^ 2

/-- The probability simplex `Δ_K` on `Fin K`. -/
def Simplex (K : ℕ) : Set (Fin K → ℝ) :=
  {p | (∀ a, 0 ≤ p a) ∧ ∑ a, p a = 1}

/-- A round's context vectors `c_{t, a} ∈ ℝ^d` for all arms `a ∈ Fin K`. -/
abbrev ContextSet (d K : ℕ) := Fin K → Fin d → ℝ

/-- Every arm context vector lies in the Euclidean unit ball `‖c_a‖₂ ≤ 1`. -/
def IsBoundedContext {d K : ℕ} (c : ContextSet d K) : Prop :=
  ∀ a : Fin K, normSq (c a) ≤ 1

/-- Private data of a single user: their context set `ctx` and potential `{0, 1}` reward
table `rew : Fin K → Bool` across arms. -/
structure UserData (d K : ℕ) where
  ctx : ContextSet d K
  ctx_bounded : IsBoundedContext ctx
  rew : Fin K → Bool

/-- Two user-data sequences `U, U'` are `t₀`-neighbors iff they agree on all rounds
other than `t₀`. -/
def NeighborAt {T d K : ℕ} (t₀ : Fin T) (U U' : Fin T → UserData d K) : Prop :=
  ∀ t : Fin T, t ≠ t₀ → U t = U' t

/-- Bandit interaction history of the first `t` rounds: `(context_s, action_s, reward_s)`. -/
abbrev BanditHist (d K : ℕ) (t : ℕ) := Fin t → ContextSet d K × Fin K × Bool

/-- A randomized online contextual bandit algorithm for `T` rounds, `d`-dimensional
contexts, and `K` arms. At round `t`, given the past bandit history and current context
set `c_t`, it outputs an action distribution in `Δ_K`. -/
structure BanditAlg (T d K : ℕ) where
  policy : ∀ (t : Fin T), BanditHist d K t.val → ContextSet d K → (Fin K → ℝ)
  policy_mem : ∀ (t : Fin T) (h : BanditHist d K t.val) (c : ContextSet d K),
    policy t h c ∈ Simplex K

/-- Bandit history observed before round `t` given user-data sequence `U` and actions `a`. -/
def histFromUserData {T d K : ℕ} (U : Fin T → UserData d K) (a : Fin T → Fin K)
    (t : Fin T) : BanditHist d K t.val :=
  fun s =>
    let idx : Fin T := ⟨s.val, Nat.lt_trans s.isLt t.isLt⟩
    ((U idx).ctx, a idx, (U idx).rew (a idx))

/-- Exact probability that `alg` outputs action sequence `a : Fin T → Fin K` on user-data
sequence `U`. -/
def actionSeqProb {T d K : ℕ} (alg : BanditAlg T d K)
    (U : Fin T → UserData d K) (a : Fin T → Fin K) : ℝ :=
  ∏ t : Fin T, alg.policy t (histFromUserData U a t) (U t).ctx (a t)

/-- Restriction of an action sequence to all rounds other than `t₀`. -/
def otherActions {T K : ℕ} (t₀ : Fin T) (a : Fin T → Fin K) :
    {t : Fin T // t ≠ t₀} → Fin K :=
  fun s => a s.1

/-- Marginal probability that all other rounds' actions `M_{-t₀}(U)` fall in event `E`. -/
def otherActionsProb {T d K : ℕ} (alg : BanditAlg T d K)
    (U : Fin T → UserData d K) (t₀ : Fin T)
    (E : Finset ({t : Fin T // t ≠ t₀} → Fin K)) : ℝ :=
  ∑ a : Fin T → Fin K,
    if otherActions t₀ a ∈ E then actionSeqProb alg U a else 0

/-- Exact `(ε, δ)`-Joint Differential Privacy (JDP): for every round `t₀`, every pair
of `t₀`-neighboring user-data sequences `U, U'`, and every event `E` on all other
rounds' actions `(a_t)_{t ≠ t₀}`, `P(M_{-t₀}(U) ∈ E) ≤ exp(ε) * P(M_{-t₀}(U') ∈ E) + δ`. -/
def IsJDP {T d K : ℕ} (ε δ : ℝ) (alg : BanditAlg T d K) : Prop :=
  ∀ t₀ : Fin T, ∀ U U' : Fin T → UserData d K,
    NeighborAt t₀ U U' →
    ∀ E : Finset ({t : Fin T // t ≠ t₀} → Fin K),
      otherActionsProb alg U t₀ E ≤
        Real.exp ε * otherActionsProb alg U' t₀ E + δ

/-- Likelihood of observing `b : Bool` from `Bernoulli(p)`. -/
def bernProb (p : ℝ) (b : Bool) : ℝ :=
  if b then p else 1 - p

/-- Bandit history observed before round `t` given contexts `ctx`, actions `a`, and
realized rewards `b`. -/
def histFromTranscript {T d K : ℕ} (ctx : Fin T → ContextSet d K)
    (a : Fin T → Fin K) (b : Fin T → Bool) (t : Fin T) : BanditHist d K t.val :=
  fun s =>
    let idx : Fin T := ⟨s.val, Nat.lt_trans s.isLt t.isLt⟩
    (ctx idx, a idx, b idx)

/-- Exact joint probability of action-reward transcript `(a, b)` under linear parameter
`θ*`, adversarial contexts `ctx`, and `Bernoulli(⟨θ*, c_{t, a_t}⟩)` rewards. -/
def transcriptProb {T d K : ℕ} (alg : BanditAlg T d K)
    (θstar : Fin d → ℝ) (ctx : Fin T → ContextSet d K)
    (a : Fin T → Fin K) (b : Fin T → Bool) : ℝ :=
  ∏ t : Fin T,
    alg.policy t (histFromTranscript ctx a b t) (ctx t) (a t) *
    bernProb (inner θstar (ctx t (a t))) (b t)

/-- Optimal expected reward `max_{a ∈ Fin K} ⟨θ*, c_a⟩` at a given context set `c`. -/
def optArmMean {d K : ℕ} (hK : 1 ≤ K) (θstar : Fin d → ℝ) (c : ContextSet d K) : ℝ :=
  haveI : Nonempty (Fin K) := ⟨⟨0, hK⟩⟩
  Finset.sup' Finset.univ Finset.univ_nonempty (fun a => inner θstar (c a))

/-- Exact `T`-round expected regret `E[∑_{t=1}^T (max_a ⟨θ*, c_{t, a}⟩ - ⟨θ*, c_{t, a_t}⟩)]`. -/
def expectedRegret {T d K : ℕ} (hK : 1 ≤ K) (alg : BanditAlg T d K)
    (θstar : Fin d → ℝ) (ctx : Fin T → ContextSet d K) : ℝ :=
  ∑ a : Fin T → Fin K, ∑ b : Fin T → Bool,
    transcriptProb alg θstar ctx a b *
    ∑ t : Fin T, (optArmMean hK θstar (ctx t) - inner θstar (ctx t (a t)))

/-- Valid adversarial-context linear contextual bandit instance: `‖θ*‖₂ ≤ 1`,
`‖c_{t, a}‖₂ ≤ 1`, and mean rewards `⟨θ*, c_{t, a}⟩ ∈ [0, 1]`. -/
def IsValidInstance {T d K : ℕ} (θstar : Fin d → ℝ)
    (ctx : Fin T → ContextSet d K) : Prop :=
  normSq θstar ≤ 1 ∧
  (∀ t, IsBoundedContext (ctx t)) ∧
  (∀ t a, 0 ≤ inner θstar (ctx t a) ∧ inner θstar (ctx t a) ≤ 1)

/-- Minimax expected regret over all `(ε, δ)`-JDP linear contextual bandit algorithms. -/
noncomputable def minimaxJDPRegret (T d K : ℕ) (hK : 1 ≤ K) (ε δ : ℝ) : ℝ :=
  sInf { R : ℝ | ∃ alg : BanditAlg T d K, IsJDP ε δ alg ∧
    ∀ θstar ctx, IsValidInstance θstar ctx → expectedRegret hK alg θstar ctx ≤ R }

/-- **Open Conjecture (Azize & Basu, COLT 2024 — Additive Privacy Cost in `(ε, δ)`-JDP
Linear Contextual Bandits)**:
There exist universal constants `C > 0` and `p, q, r, s : ℕ` such that for all
`T ≥ 2`, `d ≥ 1`, `K ≥ 2`, `ε ∈ (0, 1]`, and `δ ∈ (0, 1/2]`, there exists an
`(ε, δ)`-JDP algorithm achieving minimax expected regret
  `C * (d^p * (log K + 1)^q * (log T + 1)^r * √T + d^p * (log(1 / δ) + 1)^s * (log T + 1)^r / ε)`.
Resolving this conjecture—either proving it or refuting it via a multiplicative
`Ω(d^{c₁} √(T / ε))` lower bound—settles Azize & Basu (COLT 2024). -/
theorem main :
    ∃ C : ℝ, 0 < C ∧ ∃ p q r s : ℕ,
      ∀ T d K : ℕ, 2 ≤ T → 1 ≤ d → ∀ hK : 2 ≤ K,
      ∀ ε δ : ℝ, 0 < ε → ε ≤ 1 → 0 < δ → δ ≤ 1 / 2 →
      ∃ alg : BanditAlg T d K,
        IsJDP ε δ alg ∧
        ∀ θstar : Fin d → ℝ, ∀ ctx : Fin T → ContextSet d K,
          IsValidInstance θstar ctx →
          expectedRegret (by omega : 1 ≤ K) alg θstar ctx ≤
            C * ((d : ℝ) ^ p * (Real.log K + 1) ^ q * (Real.log T + 1) ^ r *
                  Real.sqrt T +
                 (d : ℝ) ^ p * (Real.log (1 / δ) + 1) ^ s * (Real.log T + 1) ^ r / ε) := by
  sorry

end MLOpen.JDPLinearBandits
