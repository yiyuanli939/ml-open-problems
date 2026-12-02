import Mathlib

/-!
# Multivariate Non-NTK Minimum-Norm Shallow ReLU Noisy Interpolation (d ≥ 2)

Sources:
- P. Savarese, I. Evron, D. Soudry, and N. Srebro,
  "How do infinite width bounded norm networks look in function space?", COLT 2019.
- G. Ongie, R. Willett, D. Soudry, and N. Srebro,
  "A Function Space View of Bounded Norm Infinite Width ReLU Nets: The Multivariate Case",
  ICLR 2020 (arXiv:1910.01635).
- N. Mallinar, J. B. Simon, A. Abedsoltan, P. Pandit, M. Belkin, and P. Nakkiran,
  "Benign, Tempered, or Catastrophic: Toward a Refined Taxonomy of Overfitting",
  NeurIPS 2022 (arXiv:2207.06569).
- N. Joshi, G. Vardi, and N. Srebro,
  "Noisy Interpolation Learning with Shallow Univariate ReLU Networks",
  ICLR 2024 (arXiv:2307.15396).

Setting:
Fix dimension `d ≥ 2`, a compact convex domain `Ω ⊂ ℝ^d` with positive Lebesgue volume
`0 < volume Ω`, a Lipschitz ground-truth function `f* : ℝ^d → ℝ`, and i.i.d. uniform inputs
`x_i ∼ Unif(Ω)` with independent zero-mean bounded nondegenerate noise `ξ_i` (`Var(ξ_i) > 0`),
giving noisy labels `y_i = f*(x_i) + ξ_i`.

For a finite-width two-layer ReLU network
`f(x) = c + ∑_{j=1}^m a_j max(0, ⟨w_j, x⟩ + b_j)`,
its squared-parameter cost is `(1/2) ∑_{j=1}^m (a_j² + ‖w_j‖₂²)`.
The **representation cost (`R̄`-norm)** `rBarNorm Ω f : ENNReal` is the infimum of this cost
over all finite-width two-layer ReLU networks agreeing with `f` on `Ω` (taking value `⊤` if no
such representation exists). A minimum-`R̄`-norm interpolator `f̂_n` minimizes `rBarNorm Ω f`
subject to exact interpolation `f(x_i) = y_i` for all `i ∈ Fin n`.

Open Problem (ICLR 2024, verified open Dec 2026):
In `d = 1`, Joshi–Vardi–Srebro (ICLR 2024) proved via spline total variation that minimum-`R̄`-norm
noisy ReLU interpolation is **tempered** in `L¹` excess risk and **catastrophic** in `L²` excess
risk. In fixed dimension `d ≥ 2`, the Radon-domain non-locality of `R̄` prevents spline reductions,
leaving the exact overfitting regime open:
- `main`: Conjectures tempered overfitting in `L¹` excess risk for every `d ≥ 2`.
- `l2_catastrophic_conjecture`: Conjectures catastrophic overfitting in `L²` excess risk for
  every `d ≥ 2` (resolving either statement—proving or refuting it in favor of an alternative
  regime in the benign/tempered/catastrophic taxonomy—settles the corresponding ICLR 2024 open
  question).
-/

namespace MLOpen.MultivariateReLUInterpolation

open Filter Topology MeasureTheory

/-- Euclidean inner product on `ℝ^d`. -/
def dot {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ a : Fin d, u a * v a

/-- Squared Euclidean norm `‖u‖₂²` on `ℝ^d`. -/
def normSq {d : ℕ} (u : Fin d → ℝ) : ℝ :=
  dot u u

/-- Scalar ReLU activation `max 0 t`. -/
def relu (t : ℝ) : ℝ :=
  max 0 t

/-- Evaluation of a finite-width two-layer ReLU network
`x ↦ c + ∑_{j=1}^m a_j max(0, ⟨w_j, x⟩ + b_j)`. -/
def evalReLU {d m : ℕ} (c : ℝ) (a : Fin m → ℝ)
    (w : Fin m → Fin d → ℝ) (b : Fin m → ℝ) (x : Fin d → ℝ) : ℝ :=
  c + ∑ j : Fin m, a j * relu (dot (w j) x + b j)

/-- Squared-parameter cost `(1/2) ∑_{j=1}^m (a_j² + ‖w_j‖₂²)` valued in `ENNReal`. -/
noncomputable def paramCost {d m : ℕ} (a : Fin m → ℝ) (w : Fin m → Fin d → ℝ) : ENNReal :=
  ENNReal.ofReal ((1 / 2 : ℝ) * ∑ j : Fin m, ((a j) ^ 2 + normSq (w j)))

/-- Two-layer ReLU representation cost (`R̄`-norm) of `f` on `Ω`: infimum of `paramCost` over
all finite-width two-layer ReLU networks agreeing with `f` on `Ω`. Takes value `⊤` (`sInf ∅`)
for functions admitting no finite-width ReLU representation on `Ω`. -/
noncomputable def rBarNorm {d : ℕ} (Ω : Set (Fin d → ℝ)) (f : (Fin d → ℝ) → ℝ) : ENNReal :=
  sInf { r : ENNReal |
    ∃ (m : ℕ) (c : ℝ) (a : Fin m → ℝ) (w : Fin m → Fin d → ℝ) (b : Fin m → ℝ),
      (∀ x ∈ Ω, f x = evalReLU c a w b x) ∧ r = paramCost a w }

/-- `f` is a minimum-`R̄`-norm interpolator of `(xs, ys)` on `Ω`. -/
def IsMinNormInterpolator {d n : ℕ} (Ω : Set (Fin d → ℝ))
    (xs : Fin n → Fin d → ℝ) (ys : Fin n → ℝ) (f : (Fin d → ℝ) → ℝ) : Prop :=
  (∀ i : Fin n, f (xs i) = ys i) ∧
  ∀ g : (Fin d → ℝ) → ℝ, (∀ i : Fin n, g (xs i) = ys i) → rBarNorm Ω f ≤ rBarNorm Ω g

/-- Normalized uniform Lebesgue probability measure on `Ω ⊂ ℝ^d`. -/
noncomputable def unifMeasure {d : ℕ} (Ω : Set (Fin d → ℝ)) : Measure (Fin d → ℝ) :=
  (volume Ω)⁻¹ • volume.restrict Ω

/-- `L^p` excess risk `E_p(f) = 𝔼_{x ∼ Unif(Ω)}[|f(x) - f*(x)|^p]`. -/
noncomputable def excessRisk {d : ℕ} (p : ℝ) (Ω : Set (Fin d → ℝ))
    (fStar f : (Fin d → ℝ) → ℝ) : ℝ :=
  ∫ x, |f x - fStar x| ^ p ∂(unifMeasure Ω)

/-- Product sampling measure for `n` i.i.d. uniform inputs `xs` in `Ω` and `n` i.i.d. noise
variables `ξs ∼ ν`. -/
noncomputable def sampleMeasure {d : ℕ} (Ω : Set (Fin d → ℝ)) (ν : Measure ℝ)
    [IsProbabilityMeasure ν] (n : ℕ) :
    Measure ((Fin n → Fin d → ℝ) × (Fin n → ℝ)) :=
  (Measure.pi fun _ : Fin n => unifMeasure Ω).prod (Measure.pi fun _ : Fin n => ν)

/-- Bounded zero-mean nondegenerate noise distribution on `ℝ` (`Var(ξ) > 0`). -/
def IsValidNoise (ν : Measure ℝ) : Prop :=
  IsProbabilityMeasure ν ∧
  (∃ M : ℝ, 0 < M ∧ ν {z : ℝ | M < |z|} = 0) ∧
  (∫ z, z ∂ν = 0) ∧
  (0 < ∫ z, z ^ 2 ∂ν)

/-- An interpolator rule `F` selects a minimum-`R̄`-norm interpolator of `(xs, f*(xs) + ξs)`
whenever the sample locations `xs` are pairwise distinct (an almost-sure event under
`sampleMeasure`). -/
def IsMinNormRule {d : ℕ} (Ω : Set (Fin d → ℝ)) (fStar : (Fin d → ℝ) → ℝ)
    (F : ∀ n : ℕ, (Fin n → Fin d → ℝ) → (Fin n → ℝ) → ((Fin d → ℝ) → ℝ)) : Prop :=
  ∀ (n : ℕ) (xs : Fin n → Fin d → ℝ) (ξs : Fin n → ℝ),
    Function.Injective xs →
      IsMinNormInterpolator Ω xs (fun i => fStar (xs i) + ξs i) (F n xs ξs)

/-- **Benign overfitting** in `L^p` excess risk: `E_p(f̂_n) → 0` in probability as `n → ∞`. -/
def IsBenign {d : ℕ} (p : ℝ) (Ω : Set (Fin d → ℝ)) (ν : Measure ℝ) [IsProbabilityMeasure ν]
    (fStar : (Fin d → ℝ) → ℝ)
    (F : ∀ n : ℕ, (Fin n → Fin d → ℝ) → (Fin n → ℝ) → ((Fin d → ℝ) → ℝ)) : Prop :=
  ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => sampleMeasure Ω ν n
      { s | ε ≤ excessRisk p Ω fStar (F n s.1 s.2) }) atTop (𝓝 0)

/-- **Tempered overfitting** in `L^p` excess risk: `E_p(f̂_n)` remains bounded away from both
`0` and `+∞` with probability tending to `1` as `n → ∞`. -/
def IsTempered {d : ℕ} (p : ℝ) (Ω : Set (Fin d → ℝ)) (ν : Measure ℝ) [IsProbabilityMeasure ν]
    (fStar : (Fin d → ℝ) → ℝ)
    (F : ∀ n : ℕ, (Fin n → Fin d → ℝ) → (Fin n → ℝ) → ((Fin d → ℝ) → ℝ)) : Prop :=
  ∃ c C : ℝ, 0 < c ∧ c ≤ C ∧
    Tendsto (fun n => sampleMeasure Ω ν n
      { s | excessRisk p Ω fStar (F n s.1 s.2) < c ∨
            C < excessRisk p Ω fStar (F n s.1 s.2) }) atTop (𝓝 0)

/-- **Catastrophic overfitting** in `L^p` excess risk: `E_p(f̂_n) → +∞` in probability as
`n → ∞`. -/
def IsCatastrophic {d : ℕ} (p : ℝ) (Ω : Set (Fin d → ℝ)) (ν : Measure ℝ) [IsProbabilityMeasure ν]
    (fStar : (Fin d → ℝ) → ℝ)
    (F : ∀ n : ℕ, (Fin n → Fin d → ℝ) → (Fin n → ℝ) → ((Fin d → ℝ) → ℝ)) : Prop :=
  ∀ M : ℝ,
    Tendsto (fun n => sampleMeasure Ω ν n
      { s | excessRisk p Ω fStar (F n s.1 s.2) ≤ M }) atTop (𝓝 0)

/-- **ICLR 2024 Open Problem (`L¹` Tempered Overfitting Conjecture for `d ≥ 2`)**:
For every fixed dimension `d ≥ 2`, compact convex domain `Ω ⊂ ℝ^d` with positive Lebesgue volume,
Lipschitz ground truth `f*`, bounded zero-mean nondegenerate noise `ν`, and any minimum-`R̄`-norm
two-layer ReLU interpolator rule `F`, the `L¹` excess risk exhibits tempered overfitting as
`n → ∞`. -/
theorem main :
    ∀ (d : ℕ), 2 ≤ d →
    ∀ (Ω : Set (Fin d → ℝ)), IsCompact Ω → Convex ℝ Ω → 0 < volume Ω →
    ∀ (fStar : (Fin d → ℝ) → ℝ), (∃ K : NNReal, LipschitzWith K fStar) →
    ∀ (ν : Measure ℝ) [IsProbabilityMeasure ν], IsValidNoise ν →
    ∀ (F : ∀ n : ℕ, (Fin n → Fin d → ℝ) → (Fin n → ℝ) → ((Fin d → ℝ) → ℝ)),
      IsMinNormRule Ω fStar F →
      IsTempered 1 Ω ν fStar F := by
  sorry

/-- **ICLR 2024 Open Problem (`L²` Catastrophic Overfitting Conjecture for `d ≥ 2`)**:
Under the same hypotheses as `main`, does the `L²` excess risk of minimum-`R̄`-norm two-layer
ReLU noisy interpolation in `d ≥ 2` exhibit catastrophic overfitting as `n → ∞` (extending the
1D theorem of Joshi–Vardi–Srebro, ICLR 2024)? -/
theorem l2_catastrophic_conjecture :
    ∀ (d : ℕ), 2 ≤ d →
    ∀ (Ω : Set (Fin d → ℝ)), IsCompact Ω → Convex ℝ Ω → 0 < volume Ω →
    ∀ (fStar : (Fin d → ℝ) → ℝ), (∃ K : NNReal, LipschitzWith K fStar) →
    ∀ (ν : Measure ℝ) [IsProbabilityMeasure ν], IsValidNoise ν →
    ∀ (F : ∀ n : ℕ, (Fin n → Fin d → ℝ) → (Fin n → ℝ) → ((Fin d → ℝ) → ℝ)),
      IsMinNormRule Ω fStar F →
      IsCatastrophic 2 Ω ν fStar F := by
  sorry

end MLOpen.MultivariateReLUInterpolation
