import Mathlib

/-!
# Global Single-Cluster Synchronization in Continuous-Time Self-Attention

Source: B. Geshkovski, C. Letrouit, Y. Polyanskiy, and P. Rigollet,
"The Emergence of Clusters in Self-Attention Dynamics" (NeurIPS 2023, arXiv:2305.05465)
and "A Mathematical Perspective on Transformers" (arXiv:2312.10794).

Consider `N ≥ 2` tokens `x₁(t), …, x_N(t)` on the unit sphere `S^{d-1} ⊂ ℝ^d` (`d ≥ 2`)
evolving under the continuous-time normalized self-attention ODE (`V = Q = K = I_d`,
inverse temperature `β > 0`):
  `dx_i/dt = P_{x_i^⊥}( (∑_j exp(β ⟨x_i, x_j⟩) x_j) / (∑_j exp(β ⟨x_i, x_j⟩)) )`,
where `P_{x^⊥}(v) = v - ⟨x, v⟩ x` is the tangent projection onto `T_x S^{d-1}`.

Conjecture: For every `d ≥ 2`, `N ≥ 2`, and `β > 0`, outside a measure-zero set of
initial configurations on `(S^{d-1})^N`, every solution converges as `t → ∞` to a
single synchronized cluster point `x_* ∈ S^{d-1}` (i.e. `x_i(t) → x_*` for all `i`).

Modeling note: To state "measure-zero on `(S^{d-1})^N`" cleanly using standard Lebesgue
measure `MeasureTheory.volume` on `Fin N → Fin d → ℝ` without manifold measure boilerplate,
we identify almost-everywhere on `(S^{d-1})^N` via radial projection `x_i ↦ x_i / ‖x_i‖`
from `(ℝ^d \ {0})^N`: a subset of `(S^{d-1})^N` is surface-measure zero iff its cone
preimage in `(ℝ^d)^N` has Lebesgue measure zero.
-/

namespace MLOpen.SelfAttentionClustering

open Filter Topology MeasureTheory

/-- Euclidean inner product on `ℝ^d`. -/
def dot {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ a : Fin d, u a * v a

/-- Squared Euclidean norm on `ℝ^d`. -/
def normSq {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  dot u u

/-- Unit sphere membership `‖u‖² = 1`. -/
def OnSphere {d : ℕ} (u : Fin d → ℝ) : Prop :=
  normSq u = 1

/-- Tangent-space projection `P_{x^⊥}(v) = v - ⟨x, v⟩ x`. -/
def projTan {d : ℕ} (x v : Fin d → ℝ) : Fin d → ℝ :=
  fun a => v a - dot x v * x a

/-- Softmax-weighted attention average for token `i` at inverse temperature `β`. -/
noncomputable def attnMean {N d : ℕ} (β : ℝ) (X : Fin N → Fin d → ℝ) (i : Fin N) :
    Fin d → ℝ :=
  let Z : ℝ := ∑ j : Fin N, Real.exp (β * dot (X i) (X j))
  fun a => (∑ j : Fin N, Real.exp (β * dot (X i) (X j)) * X j a) / Z

/-- Right-hand side of the normalized self-attention ODE on `(S^{d-1})^N`. -/
noncomputable def rhsSA {N d : ℕ} (β : ℝ) (X : Fin N → Fin d → ℝ) :
    Fin N → Fin d → ℝ :=
  fun i => projTan (X i) (attnMean β X i)

/-- `X : ℝ → Fin N → Fin d → ℝ` is a global forward solution on `[0, ∞)` remaining on
`(S^{d-1})^N`. -/
def IsSolution {N d : ℕ} (β : ℝ) (X : ℝ → Fin N → Fin d → ℝ) : Prop :=
  ∀ t : ℝ, 0 ≤ t →
    (∀ i : Fin N, OnSphere (X t i)) ∧
    HasDerivWithinAt X (rhsSA β (X t)) (Set.Ici 0) t

/-- Radial normalization of a nonzero configuration in `(ℝ^d)^N` onto `(S^{d-1})^N`. -/
noncomputable def normalizeConfig {N d : ℕ} (U : Fin N → Fin d → ℝ) :
    Fin N → Fin d → ℝ :=
  fun i a => U i a / Real.sqrt (normSq (U i))

/-- **Self-Attention Global Clustering Conjecture**:
For every `d ≥ 2`, `N ≥ 2`, and `β > 0`, there exists a Lebesgue-null set
`Z ⊂ (ℝ^d)^N` such that for every configuration `U ∉ Z` with all `U i ≠ 0`,
every global solution starting at `normalizeConfig U` synchronizes to a single
cluster point `x_* ∈ S^{d-1}` as `t → ∞`. -/
theorem main :
    ∀ d N : ℕ, 2 ≤ d → 2 ≤ N →
    ∀ β : ℝ, 0 < β →
    ∃ Z : Set (Fin N → Fin d → ℝ), volume Z = 0 ∧
      ∀ U : Fin N → Fin d → ℝ, U ∉ Z → (∀ i : Fin N, normSq (U i) ≠ 0) →
      ∀ X : ℝ → Fin N → Fin d → ℝ,
        IsSolution β X → X 0 = normalizeConfig U →
        ∃ xst : Fin d → ℝ, OnSphere xst ∧
          ∀ i : Fin N, Tendsto (fun t => X t i) atTop (𝓝 xst) := by
  sorry

end MLOpen.SelfAttentionClustering
