import Mathlib

/-!
# Equality of Local Functional Dimension and Persistent Pseudodimension for ReLU Networks

Sources:
- J. E. Grigsby and K. Lindsey, "On Functional Dimension and Persistent Pseudodimension",
  Oct 2024, arXiv:2410.17191 (Conjecture 1).
- G. Grillo and G. Montúfar, "Functional Dimension and Identifiability of ReLU Networks",
  May 2026, arXiv:2605.03601.

Setting:
Fix a feedforward ReLU neural network architecture with input dimension `n₀ ≥ 1`,
positive hidden layer widths `hidden : List ℕ` (with `∀ w ∈ hidden, 1 ≤ w`), and scalar
output dimension `1`. Let `D = paramDim n₀ hidden` be the total number of weights and
biases, so parameter space is `Ω = (Fin D → ℝ)` equipped with Lebesgue measure `volume`,
and let `realize n₀ hidden θ : (Fin n₀ → ℝ) → ℝ` be the realized function at parameter `θ`.

1. **Local functional dimension (`dim_fun(θ)`)**:
   The supremum over all finite input batches `Z : Fin m → (Fin n₀ → ℝ)` for which the
   evaluation map `ev_Z(θ') = (realize θ' (Z j))_j` is differentiable at `θ`, of the
   linear-map rank of its differential `fderiv ℝ (ev_Z) θ`.
2. **Persistent pseudodimension (`dim_{p-VC^Δ}(F, θ)`)**:
   The largest `k : ℕ` such that for every `ε > 0`, the local function family
   `{ realize θ' | dist θ' θ < ε }` strictly pseudo-shatters some `k` input points
   `x : Fin k → (Fin n₀ → ℝ)` with thresholds `t : Fin k → ℝ`.

Known (Grigsby & Lindsey, Oct 2024):
`dim_fun(θ) ≤ dim_{p-VC^Δ}(F, θ)` holds for all `θ`.

Open Problem (`main`, Grigsby–Lindsey Conjecture 1):
For every valid feedforward ReLU architecture `(n₀, hidden, 1)`, for Lebesgue-almost
every parameter `θ ∈ ℝ^D`, `dim_fun(θ) = dim_{p-VC^Δ}(F, θ)`.
-/

namespace MLOpen.ReLUFunctionalPseudodimension

open MeasureTheory

/-- Total number of scalar parameters (weights and biases) of a feedforward ReLU
network with input dimension `n₀`, hidden widths `hidden`, and scalar output `1`. -/
def paramDim : ℕ → List ℕ → ℕ
  | n₀, [] => n₀ + 1
  | n₀, w :: rest => w * n₀ + w + paramDim w rest

/-- Realization map of a feedforward ReLU network with input dimension `n₀`, hidden
widths `hidden`, and scalar output `1`, mapping parameters `θ : Fin (paramDim n₀ hidden) → ℝ`
and input `x : Fin n₀ → ℝ` to a real output. -/
def realize : (n₀ : ℕ) → (hidden : List ℕ) →
    (Fin (paramDim n₀ hidden) → ℝ) → (Fin n₀ → ℝ) → ℝ
  | n₀, [], θ, x =>
      (∑ j : Fin n₀, θ ⟨j.1, Nat.lt_succ_of_lt j.2⟩ * x j) +
        θ ⟨n₀, Nat.lt_succ_self n₀⟩
  | n₀, w :: rest, θ, x =>
      let h : Fin w → ℝ := fun i =>
        max 0 (
          (∑ j : Fin n₀,
            θ ⟨i.1 * n₀ + j.1, by
              have h1 : i.1 * n₀ + j.1 < w * n₀ := by
                calc i.1 * n₀ + j.1
                    < i.1 * n₀ + n₀ := Nat.add_lt_add_left j.2 _
                  _ = (i.1 + 1) * n₀ := by ring
                  _ ≤ w * n₀ := Nat.mul_le_mul_right n₀ i.2
              simp only [paramDim]; omega⟩ * x j) +
          θ ⟨w * n₀ + i.1, by simp only [paramDim]; omega⟩)
      let θRest : Fin (paramDim w rest) → ℝ := fun k =>
        θ ⟨w * n₀ + w + k.1, by simp only [paramDim]; omega⟩
      realize w rest θRest h

/-- Batch evaluation map `ev_Z(θ) = (realize n₀ hidden θ (Z j))_{j : Fin m}` on a finite
tuple of `m` input points `Z`. -/
def evalMap (n₀ : ℕ) (hidden : List ℕ) {m : ℕ} (Z : Fin m → Fin n₀ → ℝ)
    (θ : Fin (paramDim n₀ hidden) → ℝ) : Fin m → ℝ :=
  fun j => realize n₀ hidden θ (Z j)

/-- **Local functional dimension** `dim_fun(θ)` (Grigsby & Lindsey, 2024):
the supremum over all finite batches `Z : Fin m → (Fin n₀ → ℝ)` at which `evalMap Z`
is Fréchet-differentiable at `θ`, of the rank of its Jacobian `fderiv ℝ (evalMap Z) θ`. -/
noncomputable def dimFun (n₀ : ℕ) (hidden : List ℕ)
    (θ : Fin (paramDim n₀ hidden) → ℝ) : ℕ :=
  sSup {r : ℕ | ∃ (m : ℕ) (Z : Fin m → Fin n₀ → ℝ),
    DifferentiableAt ℝ (evalMap n₀ hidden Z) θ ∧
    Module.finrank ℝ (LinearMap.range (fderiv ℝ (evalMap n₀ hidden Z) θ).toLinearMap) = r}

/-- Strict pseudo-shattering of `k` points by a real-valued function family `F`:
there exist inputs `x : Fin k → (Fin n₀ → ℝ)` and thresholds `t : Fin k → ℝ` such that
every strict sign pattern `s : Fin k → Bool` is realized by some `f ∈ F`. -/
def PseudoShatters {n₀ : ℕ} (F : Set ((Fin n₀ → ℝ) → ℝ)) (k : ℕ) : Prop :=
  ∃ (x : Fin k → Fin n₀ → ℝ) (t : Fin k → ℝ),
    ∀ s : Fin k → Bool, ∃ f ∈ F,
      ∀ i : Fin k, if s i then t i < f (x i) else f (x i) < t i

/-- Local realization family within an `ε`-ball around parameter `θ` (all norms on
`Fin D → ℝ` are equivalent, so the `ε → 0` persistent pseudodimension is norm-invariant). -/
def localFamily (n₀ : ℕ) (hidden : List ℕ)
    (θ : Fin (paramDim n₀ hidden) → ℝ) (ε : ℝ) : Set ((Fin n₀ → ℝ) → ℝ) :=
  {f | ∃ θ' : Fin (paramDim n₀ hidden) → ℝ, dist θ' θ < ε ∧ f = realize n₀ hidden θ'}

/-- **Persistent pseudodimension** `dim_{p-VC^Δ}(F, θ)` (Grigsby & Lindsey, 2024):
the largest `k : ℕ` such that for every `ε > 0`, the local family `localFamily θ ε`
strictly pseudo-shatters some `k`-tuple of inputs. -/
noncomputable def dimPersistentVC (n₀ : ℕ) (hidden : List ℕ)
    (θ : Fin (paramDim n₀ hidden) → ℝ) : ℕ :=
  sSup {k : ℕ | ∀ ε : ℝ, 0 < ε → PseudoShatters (localFamily n₀ hidden θ ε) k}

/-- **Grigsby–Lindsey Conjecture 1 (Oct 2024, arXiv:2410.17191)**:
For every feedforward ReLU network architecture with input dimension `n₀ ≥ 1`, positive
hidden widths `hidden`, and scalar output `1`, the local functional dimension equals the
persistent pseudodimension for Lebesgue-almost every parameter `θ ∈ ℝ^D`. -/
theorem main :
    ∀ (n₀ : ℕ) (hidden : List ℕ), 1 ≤ n₀ → (∀ w ∈ hidden, 1 ≤ w) →
      ∀ᵐ θ : Fin (paramDim n₀ hidden) → ℝ ∂volume,
        dimFun n₀ hidden θ = dimPersistentVC n₀ hidden θ := by
  sorry

end MLOpen.ReLUFunctionalPseudodimension
