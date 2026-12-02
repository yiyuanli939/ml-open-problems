import Mathlib

/-!
# Insufficiency of the `U`-Robust Shattering Dimension for Adversarially Robust PAC Learning

Sources:
- O. Montasser, S. Hanneke, and N. Srebro,
  "VC Classes are Adversarially Robustly Learnable, but Only Improperly",
  COLT 2019, PMLR 99:2512–2530, arXiv:1902.04217.
- O. Montasser, S. Hanneke, and N. Srebro,
  "Adversarially Robust Learning: A Generic Minimax Optimal Learner and Characterization",
  NeurIPS 2022, arXiv:2209.07369.
- P. Gourdeau, T. Lechner, and R. Urner,
  "On the Computability of Robust PAC Learning",
  COLT 2024, PMLR 247:2092–2121, arXiv:2406.10161.

Setting:
Let `X` be an instance space, `U : X → Set X` a perturbation map with `∀ x, x ∈ U x`,
and `H ⊆ (X → Bool)` a binary hypothesis class. A hypothesis `h` is *robustly consistent*
with `(x, y)` iff `∀ z ∈ U x, h z = y`.

1. **Local `U`-robust shattering dimension (`dim_U(H)`)**:
   A sequence `z : Fin k → X` is `U`-robustly shattered by `H` if there exist witness
   pairs `x₀, x₁ : Fin k → X` with `z i ∈ U (x₀ i) ∩ U (x₁ i)` for all `i`, such that
   every labeling `y : Fin k → Bool` is robustly realized on `(x_{y i} i, y i)` by some
   `h ∈ H`. When `U(x) = {x}`, this coincides with standard VC shattering.
2. **Global one-inclusion graph dimension (`D_U(H)`)**:
   Montasser, Hanneke, and Srebro (NeurIPS 2022) proved that `H` is adversarially
   robustly PAC learnable w.r.t. `U` iff the global one-inclusion graph complexity
   `D_U(H)` is finite, which is equivalent to the existence of deterministic global
   one-inclusion graph orientations (transductive learners `σ : (Fin m → X × Bool) → (X → Bool)`)
   achieving arbitrarily small normalized worst-case adversarial out-degree
   `(advOutDeg U σ S) / (m + 1) ≤ ε` over all robustly realizable `(m + 1)`-samples `S`.

Open Problem (`main`, NeurIPS 2022):
Does there exist `(X, U, H)` with `∀ x, x ∈ U x` having finite local `U`-robust
shattering dimension (`dim_U(H) < ∞`) yet infinite global one-inclusion dimension
(`D_U(H) = ∞`, i.e., not adversarially robustly PAC learnable)?
-/

namespace MLOpen.RobustShatteringGap

open Classical

/-- A classifier `h : X → Bool` is `U`-robustly consistent with labeled example `(x, y)`
if it predicts `y` throughout the entire perturbation region `U x`. -/
def RobustlyConsistent {X : Type} (U : X → Set X) (h : X → Bool) (x : X) (y : Bool) : Prop :=
  ∀ z ∈ U x, h z = y

/-- A labeled sample `S : Fin n → X × Bool` is `U`-robustly realizable by `H` if some
hypothesis `h ∈ H` is robustly consistent with every example in `S`. -/
def RobustlyRealizable {X : Type} (U : X → Set X) (H : Set (X → Bool))
    {n : ℕ} (S : Fin n → X × Bool) : Prop :=
  ∃ h ∈ H, ∀ i : Fin n, RobustlyConsistent U h (S i).1 (S i).2

/-- `H` `U`-robustly shatters `k` points (Montasser–Hanneke–Srebro 2019 / 2022):
there exist points `z : Fin k → X` and witness pairs `x₀, x₁ : Fin k → X` with
`z i ∈ U (x₀ i) ∩ U (x₁ i)` for all `i`, such that for every labeling `y : Fin k → Bool`
some `h ∈ H` is robustly consistent with `((if y i then x₁ i else x₀ i), y i)` for all `i`. -/
def RobustShatters {X : Type} (U : X → Set X) (H : Set (X → Bool)) (k : ℕ) : Prop :=
  ∃ (z x₀ x₁ : Fin k → X),
    (∀ i : Fin k, z i ∈ U (x₀ i) ∧ z i ∈ U (x₁ i)) ∧
    ∀ y : Fin k → Bool, ∃ h ∈ H,
      ∀ i : Fin k, RobustlyConsistent U h (if y i then x₁ i else x₀ i) (y i)

/-- Finiteness of the local `U`-robust shattering dimension `dim_U(H) < ∞`. -/
def FiniteDimU {X : Type} (U : X → Set X) (H : Set (X → Bool)) : Prop :=
  ∃ d : ℕ, ∀ k : ℕ, RobustShatters U H k → k ≤ d

/-- A deterministic orientation of the global one-inclusion graph `G_{m+1}(H, U)`
(equivalently, a deterministic improper learner mapping an `m`-sample to a classifier). -/
abbrev Orientation (X : Type) (m : ℕ) : Type :=
  (Fin m → X × Bool) → (X → Bool)

/-- Adversarial out-degree of a vertex `S : Fin (m + 1) → X × Bool` in the global
one-inclusion graph `G_{m+1}(H, U)` under orientation `σ`: the number of held-out
coordinates `i` on which `σ (S ∘ i.succAbove)` suffers a `U`-adversarial error on `S i`. -/
noncomputable def advOutDeg {X : Type} (U : X → Set X) {m : ℕ}
    (σ : Orientation X m) (S : Fin (m + 1) → X × Bool) : ℕ :=
  (Finset.univ.filter (fun i : Fin (m + 1) =>
    ¬ RobustlyConsistent U (σ (S ∘ i.succAbove)) (S i).1 (S i).2)).card

/-- Finiteness of the Montasser–Hanneke–Srebro global one-inclusion dimension
`D_U(H) < ∞` (characterizing adversarially robust PAC learnability):
for every `ε > 0`, there exists `m : ℕ` and an orientation `σ` of `G_{m+1}(H, U)`
whose normalized adversarial out-degree is at most `ε` on every robustly realizable
`(m + 1)`-sample `S`. -/
def FiniteGlobalDimU {X : Type} (U : X → Set X) (H : Set (X → Bool)) : Prop :=
  ∀ ε : ℝ, 0 < ε →
    ∃ m : ℕ, ∃ σ : Orientation X m,
      ∀ S : Fin (m + 1) → X × Bool, RobustlyRealizable U H S →
        (advOutDeg U σ S : ℝ) ≤ ε * ((m + 1 : ℕ) : ℝ)

/-- **Insufficiency of `dim_U(H)` Conjecture (Montasser–Hanneke–Srebro, NeurIPS 2022)**:
There exists an instance space `X`, a reflexive perturbation map `U : X → Set X`, and a
hypothesis class `H ⊆ (X → Bool)` with finite local `U`-robust shattering dimension
(`dim_U(H) < ∞`) yet infinite global one-inclusion dimension (`D_U(H) = ∞`). -/
theorem main :
    ∃ (X : Type) (U : X → Set X) (H : Set (X → Bool)),
      (∀ x : X, x ∈ U x) ∧ FiniteDimU U H ∧ ¬ FiniteGlobalDimU U H := by
  sorry

end MLOpen.RobustShatteringGap
