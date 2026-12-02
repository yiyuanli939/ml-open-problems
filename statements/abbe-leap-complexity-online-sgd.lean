import Mathlib

/-!
# Leap Complexity Conjecture for One-Pass (Online) SGD Feature Learning

Sources:
- E. Abbe, E. Boix-Adserà, and T. Misiakiewicz,
  "SGD Learning on Neural Networks: Leap Complexity and Saddle-to-Saddle Dynamics",
  COLT 2023, PMLR Vol. 195, pp. 2552–2623 (arXiv:2302.11055).
- Sharpened to one-pass (no-reuse) online SGD vs. multi-pass batch reuse by:
  Y. Dandi, E. Troiani, L. Arnaboldi, L. Pesce, L. Zdeborová, and F. Krzakala (ICML 2024);
  L. Arnaboldi, Y. Dandi, F. Krzakala, L. Pesce, and L. Stephan (NeurIPS 2024, arXiv:2405.15459).

Setting:
Consider a `P`-junta target `g : {-1, +1}^P → ℝ` embedded into the `d`-dimensional Boolean
hypercube `{-1, +1}^d` (`d ≥ P`), with Fourier-Walsh expansion
`g(x) = ∑_{S ⊆ [P]} ĝ(S) χ_S(x)` and Fourier support `supp(g) = {S | ĝ(S) ≠ 0}`.
Its **leap complexity** `Leap(g)` (Abbe–Boix-Adserà–Misiakiewicz, COLT 2023) is the minimum
integer `k` such that `supp(g)` admits an ordering `(S_0, …, S_{m-1})` with
`|S_j \ ⋃_{i < j} S_i| ≤ k` for every `j`.

We train a finite-width two-layer neural network `f_θ(x) = ∑_{j=1}^m a_j σ(⟨w_j, x⟩ + b_j)`
from isotropic symmetric random initialization using **vanilla one-pass (online) SGD** on fresh
i.i.d. uniform samples `x_0, …, x_{T-1} ∈ {-1, +1}^d` with squared loss `(1/2)(f_θ(x_t) - f*(x_t))²`.

Conjecture (`main`):
For a generic `P`-junta template `g` with leap complexity `k = Leap(g)`:
1. (Upper bound, `k ≥ 1`) For every `ε > 0`, vanilla one-pass SGD achieves population `L²` risk
   `≤ ε` with probability `≥ 2/3` using `T ≤ C · d^{max(k, 2)} · (log d)^c` fresh samples
   (and polynomial width `m(d)`).
2. (Matching lower bound, `k ≥ 2`) For every `δ > 0`, smooth activation `(σ, σ')`, polynomial
   width `m(d) ≤ C_m · d^q`, bounded nonnegative step-size schedule `η`, and isotropic
   initialization scales, `O(d^{max(k, 2) - δ})` fresh samples fail to achieve small constant risk
   with probability `≥ 2/3` for all sufficiently large `d`.
-/

namespace MLOpen.AbbeLeapComplexity

open Filter MeasureTheory

/-- Boolean spin mapping `Bool → {-1, +1} ⊂ ℝ`. -/
def spin (b : Bool) : ℝ :=
  if b then 1 else -1

/-- Fourier-Walsh character `χ_S(x) = ∏_{i ∈ S} spin (x i)` on `{-1, +1}^d`. -/
def walsh {d : ℕ} (S : Finset (Fin d)) (x : Fin d → Bool) : ℝ :=
  ∏ i ∈ S, spin (x i)

/-- Uniform expectation over the Boolean hypercube `{-1, +1}^d`. -/
noncomputable def unifAvg {d : ℕ} (h : (Fin d → Bool) → ℝ) : ℝ :=
  (∑ x : Fin d → Bool, h x) / ((2 : ℝ) ^ d)

/-- Fourier-Walsh coefficient `f̂(S) = 𝔼_{x ∼ Unif({±1}^d)}[f(x) χ_S(x)]`. -/
noncomputable def fHat {d : ℕ} (f : (Fin d → Bool) → ℝ) (S : Finset (Fin d)) : ℝ :=
  unifAvg (fun x => f x * walsh S x)

/-- Fourier support `supp(f) = {S ⊆ Fin d | f̂(S) ≠ 0}`. -/
noncomputable def fourierSupp {d : ℕ} (f : (Fin d → Bool) → ℝ) :
    Finset (Finset (Fin d)) :=
  Finset.univ.filter (fun S => fHat f S ≠ 0)

/-- A family `ℱ` of coordinate subsets has leap complexity at most `k` if `ℱ` can be ordered
as `(S_0, …, S_{m-1})` without duplicates so that each `S_j` introduces at most `k` new
coordinates beyond `⋃_{i < j} S_i`. -/
def HasLeapBound {d : ℕ} (ℱ : Finset (Finset (Fin d))) (k : ℕ) : Prop :=
  ∃ L : List (Finset (Fin d)),
    L.Nodup ∧
    (∀ S, S ∈ L ↔ S ∈ ℱ) ∧
    ∀ j : Fin L.length,
      (L[j] \ (Finset.univ.filter (fun i : Fin L.length => i < j)).biUnion
        (fun i => L[i])).card ≤ k

/-- Exact combinatorial leap complexity of a Fourier support family `ℱ`. -/
noncomputable def suppLeap {d : ℕ} (ℱ : Finset (Finset (Fin d))) : ℕ :=
  sInf {k : ℕ | HasLeapBound ℱ k}

/-- Exact Abbe–Boix-Adserà–Misiakiewicz (COLT 2023) leap complexity `Leap(f)` of a Boolean
function `f : {-1, +1}^d → ℝ`. -/
noncomputable def leapComplexity {d : ℕ} (f : (Fin d → Bool) → ℝ) : ℕ :=
  suppLeap (fourierSupp f)

/-- Construct a `P`-junta from Fourier coefficients `α` supported on `ℱ`. -/
def juntaFromCoeffs {P : ℕ} (ℱ : Finset (Finset (Fin P))) (α : ℱ → ℝ)
    (x : Fin P → Bool) : ℝ :=
  ∑ S : ℱ, α S * walsh S.val x

/-- Embed a `P`-junta `g` on the first `P` coordinates of `{-1, +1}^d` (`P ≤ d`). -/
def embedJunta {P d : ℕ} (hPd : P ≤ d) (g : (Fin P → Bool) → ℝ)
    (x : Fin d → Bool) : ℝ :=
  g (fun i => x ⟨i.val, Nat.lt_of_lt_of_le i.isLt hPd⟩)

/-- Parameters of a width-`m` two-layer neural network on `{-1, +1}^d`. -/
structure TwoLayerParams (m d : ℕ) where
  a : Fin m → ℝ
  w : Fin m → Fin d → ℝ
  b : Fin m → ℝ

/-- Evaluation `f_θ(x) = ∑_{j=1}^m a_j σ(⟨w_j, x⟩ + b_j)` of a two-layer neural network. -/
def evalNet {m d : ℕ} (σ : ℝ → ℝ) (θ : TwoLayerParams m d) (x : Fin d → Bool) : ℝ :=
  ∑ j : Fin m, θ.a j * σ ((∑ i : Fin d, θ.w j i * spin (x i)) + θ.b j)

/-- Single vanilla online SGD step on fresh sample `x ∈ {-1, +1}^d` with squared loss
`(1/2)(f_θ(x) - f*(x))²`, activation `(σ, σ')`, and learning rate `η`. -/
def sgdStep {m d : ℕ} (σ σ' : ℝ → ℝ) (fStar : (Fin d → Bool) → ℝ) (η : ℝ)
    (θ : TwoLayerParams m d) (x : Fin d → Bool) : TwoLayerParams m d :=
  let err : ℝ := evalNet σ θ x - fStar x
  let pre : Fin m → ℝ := fun j => (∑ i : Fin d, θ.w j i * spin (x i)) + θ.b j
  { a := fun j => θ.a j - η * err * σ (pre j)
    w := fun j i => θ.w j i - η * err * θ.a j * σ' (pre j) * spin (x i)
    b := fun j => θ.b j - η * err * θ.a j * σ' (pre j) }

/-- Result of running `T` steps of one-pass (online) SGD on fresh samples `xs : Fin T → {±1}^d`
with step-size schedule `η : ℕ → ℝ` starting from `θ₀`. -/
def sgdRun {m d T : ℕ} (σ σ' : ℝ → ℝ) (fStar : (Fin d → Bool) → ℝ)
    (η : ℕ → ℝ) (θ₀ : TwoLayerParams m d) (xs : Fin T → (Fin d → Bool)) :
    TwoLayerParams m d :=
  (List.finRange T).foldl (fun θ t => sgdStep σ σ' fStar (η t.val) θ (xs t)) θ₀

/-- Population `L²` risk `𝔼_{x ∼ Unif({±1}^d)}[(f_θ(x) - f*(x))²]`. -/
noncomputable def popRisk {m d : ℕ} (σ : ℝ → ℝ) (fStar : (Fin d → Bool) → ℝ)
    (θ : TwoLayerParams m d) : ℝ :=
  unifAvg (fun x => (evalNet σ θ x - fStar x) ^ 2)

/-- Rademacher sign tuple for isotropic symmetric random initialization of a width-`m`
two-layer network in dimension `d`. -/
abbrev InitSign (m d : ℕ) := (Fin m → Bool) × (Fin m → Fin d → Bool)

/-- Isotropic symmetric initialization `a_j = ± r_a`, `w_{j,i} = ± r_w / √d`, `b_j = b₀ j`.
Because the distribution over `InitSign m d` is invariant under coordinate permutations of
`Fin d`, `sgdSuccessProb` is identical for every `P`-coordinate embedding of a `P`-junta. -/
noncomputable def initParams {m d : ℕ} (r_a r_w : ℝ) (b₀ : Fin m → ℝ)
    (s : InitSign m d) : TwoLayerParams m d where
  a := fun j => r_a * spin (s.1 j)
  w := fun j i => (r_w / Real.sqrt (d : ℝ)) * spin (s.2 j i)
  b := b₀

/-- Exact probability (over uniform i.i.d. initialization signs `InitSign m d` and uniform
fresh online samples `Fin T → (Fin d → Bool)`) that `T`-step one-pass SGD achieves
population `L²` risk at most `ε`. -/
noncomputable def sgdSuccessProb {m d : ℕ} (T : ℕ) (σ σ' : ℝ → ℝ)
    (fStar : (Fin d → Bool) → ℝ) (η : ℕ → ℝ)
    (r_a r_w : ℝ) (b₀ : Fin m → ℝ) (ε : ℝ) : ℝ :=
  letI := Classical.decPred
    (fun p : InitSign m d × (Fin T → (Fin d → Bool)) =>
      popRisk σ fStar (sgdRun σ σ' fStar η (initParams r_a r_w b₀ p.1) p.2) ≤ ε)
  ((Finset.univ.filter (fun p : InitSign m d × (Fin T → (Fin d → Bool)) =>
      popRisk σ fStar (sgdRun σ σ' fStar η (initParams r_a r_w b₀ p.1) p.2) ≤ ε)).card : ℝ) /
    (Fintype.card (InitSign m d × (Fin T → (Fin d → Bool))) : ℝ)

/-- Upper-bound half of the COLT 2023 Leap Complexity Conjecture for a `P`-junta template `g`
with leap complexity `k`: for every `ε > 0`, one-pass SGD with polynomial width achieves risk
`≤ ε` with probability `≥ 2/3` in `T ≤ C · d^{max(k, 2)} · (log d)^c` steps for all large `d`. -/
def AchievesLeapUpperBound {P : ℕ} (g : (Fin P → Bool) → ℝ) (k : ℕ) : Prop :=
  ∀ ε : ℝ, 0 < ε →
    ∃ (σ σ' : ℝ → ℝ), (∀ z, HasDerivAt σ (σ' z) z) ∧
    ∃ (C c C_m : ℝ) (q d₀ : ℕ) (hPd₀ : P ≤ d₀), 0 < C ∧ 0 ≤ c ∧ 0 < C_m ∧
      ∀ (d : ℕ) (hd : d₀ ≤ d),
        ∃ (m T : ℕ) (η : ℕ → ℝ) (r_a r_w : ℝ) (b₀ : Fin m → ℝ),
          (m : ℝ) ≤ C_m * (d : ℝ) ^ q ∧
          (T : ℝ) ≤ C * (d : ℝ) ^ (max k 2) * (Real.log (d : ℝ)) ^ c ∧
          (∀ t, 0 ≤ η t) ∧
          (2 / 3 : ℝ) ≤
            sgdSuccessProb T σ σ' (embedJunta (le_trans hPd₀ hd) g) η r_a r_w b₀ ε

/-- Lower-bound half of the COLT 2023 Leap Complexity Conjecture for a `P`-junta template `g`
with leap complexity `k ≥ 2`: for every `δ > 0`, smooth activation `(σ, σ')`, polynomial width,
and bounded nonnegative step-size schedule, `O(d^{max(k, 2) - δ})` fresh samples fail to reach
small constant risk with probability `≥ 2/3` for all sufficiently large `d`. -/
def SatisfiesLeapLowerBound {P : ℕ} (g : (Fin P → Bool) → ℝ) (k : ℕ) : Prop :=
  ∃ ε₀ : ℝ, 0 < ε₀ ∧
    ∀ (σ σ' : ℝ → ℝ), (∀ z, HasDerivAt σ (σ' z) z) →
    ∀ (q : ℕ) (C_m C C_η δ : ℝ), 0 < C_m → 0 < C → 0 < C_η → 0 < δ →
      ∃ (d₀ : ℕ) (hPd₀ : P ≤ d₀),
        ∀ (d : ℕ) (hd : d₀ ≤ d),
          ∀ (m T : ℕ) (η : ℕ → ℝ) (r_a r_w : ℝ) (b₀ : Fin m → ℝ),
            (m : ℝ) ≤ C_m * (d : ℝ) ^ q →
            (T : ℝ) ≤ C * (d : ℝ) ^ ((max k 2 : ℝ) - δ) →
            (∀ t, 0 ≤ η t ∧ η t ≤ C_η) →
            sgdSuccessProb T σ σ' (embedJunta (le_trans hPd₀ hd) g) η r_a r_w b₀ ε₀ <
              (2 / 3 : ℝ)

/-- **Abbe–Boix-Adserà–Misiakiewicz (COLT 2023) Leap Complexity Conjecture for One-Pass SGD**:
For every `P ≥ 1` and every Fourier support `ℱ ⊆ 2^{[P]}` with leap complexity `k = suppLeap ℱ ≥ 1`,
there exists a Lebesgue-null exceptional set `Z ⊂ ℝ^ℱ` of coefficient vectors such that every
generic `P`-junta `g = juntaFromCoeffs ℱ α` (`α ∉ Z`):
- satisfies `leapComplexity g = k` and the `Õ(d^{max(k, 2)})` one-pass SGD upper bound; and
- whenever `k ≥ 2`, satisfies the matching `Ω(d^{max(k, 2) - δ})` one-pass SGD lower bound. -/
theorem main :
    ∀ (P : ℕ) (ℱ : Finset (Finset (Fin P))),
      1 ≤ suppLeap ℱ →
      ∃ Z : Set (ℱ → ℝ), volume Z = 0 ∧
        ∀ α : ℱ → ℝ, α ∉ Z →
          let g := juntaFromCoeffs ℱ α
          let k := suppLeap ℱ
          leapComplexity g = k ∧
          AchievesLeapUpperBound g k ∧
          (2 ≤ k → SatisfiesLeapLowerBound g k) := by
  sorry

end MLOpen.AbbeLeapComplexity
