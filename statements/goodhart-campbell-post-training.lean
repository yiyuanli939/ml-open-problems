import Mathlib

/-!
# Goodhart–Campbell Phase Transition & Dependent-Tail f-Divergence Limits in Post-Training

Sources:
- T. Kwa, D. Thomas, and A. Garriga-Alonso,
  "Catastrophic Goodhart: Regularizing RLHF with KL Divergence Does Not Mitigate Heavy-Tailed
  Reward Misspecification", NeurIPS 2024 (arXiv:2407.14503).
- A. Huang, W. Zhan, T. Xie, J. D. Lee, W. Sun, A. Krishnamurthy, and D. J. Foster,
  "Correcting the Mythos of KL-Regularization: Direct Alignment without Overoptimization via
  Chi-Squared Preference Optimization" (χPO), ICLR 2025 (arXiv:2407.13399).
- J. Wang and J. Huang,
  "Reward Hacking as Equilibrium under Finite Evaluation", Mar 2026 (arXiv:2603.28063).
- A. Huang et al., Nov 2026 (arXiv:2611.14467).

Setting:
Given a reference probability measure `π₀` on a measurable space `Ω`, true utility `V : Ω → ℝ`,
proxy error `X : Ω → ℝ`, proxy reward `U = V + X`, and a convex divergence generator `f : ℝ → ℝ`
with `f 1 = 0` (such as KL `r ↦ r log r - r + 1` or `χ²` `r ↦ (r - 1)²`), consider the
`f`-divergence regularized policy optimization objective for `β > 0`:
`J_β(g) = ∫ g(ω) U(ω) dπ₀(ω) - β ∫ f(g(ω)) dπ₀(ω)`
over valid probability densities `g = dπ/dπ₀ ≥ 0` with `∫ g dπ₀ = 1`.

Open Problems (verified open Dec 2026):
1. (`main`) **Dependent-Error `f`-Divergence Goodhart Threshold**: Extend Kwa–Thomas–Garriga-Alonso
   (NeurIPS 2024) from independent `(V, X)` under KL to general dependent `(V, X)` under arbitrary
   superlinear convex `f`-divergences: if `V` is unbounded above, `X` has sub-exponential upper
   tails, `(V, X)` has nonnegative upper-tail association, and low-`V` states vanish in the upper
   tail of `U = V + X`, then every family of regularized optima `g_β` avoids Catastrophic Goodhart
   (`lim_{β → 0⁺} 𝔼_{g_β}[V] = +∞`).
2. (`goodhart_campbell_threshold`) **Goodhart–Campbell Capability Threshold `B*`** (Wang & Huang,
   Mar 2026): Under finite `n`-sample empirical proxy optimization with `f`-divergence budget `B`,
   when true utility is a concave function of the empirical proxy that is locally positively
   correlated with the proxy under `π₀` yet degrades below baseline in the upper proxy tail,
   there exists a sharp critical capability threshold `B* > 0` separating genuine alignment
   improvement (`0 < B < B*`) from evaluation-subverting capability degradation (`B* < B`).
-/

namespace MLOpen.GoodhartCampbell

open Filter Topology MeasureTheory

/-- Canonical KL divergence generator `f(r) = r log r - r + 1`. -/
noncomputable def klGen (r : ℝ) : ℝ :=
  r * Real.log r - r + 1

/-- Canonical `χ²` divergence generator `f(r) = (r - 1)²`. -/
def chiSqGen (r : ℝ) : ℝ :=
  (r - 1) ^ 2

/-- Superlinear convex `f`-divergence generator on `[0, ∞)` normalized by `f 1 = 0`. -/
def IsSuperlinearFDiv (f : ℝ → ℝ) : Prop :=
  ConvexOn ℝ (Set.Ici 0) f ∧
  f 1 = 0 ∧
  Tendsto (fun r : ℝ => f r / r) atTop atTop

/-- `g : Ω → ℝ` is a valid probability density with respect to the reference measure `π₀`. -/
def IsDensity {Ω : Type*} [MeasurableSpace Ω] (π₀ : Measure Ω) (g : Ω → ℝ) : Prop :=
  Measurable g ∧ (∀ ω, 0 ≤ g ω) ∧ (∫ ω, g ω ∂π₀ = 1)

/-- `f`-divergence `D_f(g · π₀ ‖ π₀) = ∫ f(g(ω)) dπ₀(ω)`. -/
noncomputable def fDiv {Ω : Type*} [MeasurableSpace Ω]
    (f : ℝ → ℝ) (π₀ : Measure Ω) (g : Ω → ℝ) : ℝ :=
  ∫ ω, f (g ω) ∂π₀

/-- Admissible density for proxy reward `U` and generator `f`: valid density with integrable
proxy reward and finite `f`-divergence integral. -/
def IsAdmissibleDensity {Ω : Type*} [MeasurableSpace Ω]
    (f : ℝ → ℝ) (π₀ : Measure Ω) (U : Ω → ℝ) (g : Ω → ℝ) : Prop :=
  IsDensity π₀ g ∧
  Integrable (fun ω => g ω * U ω) π₀ ∧
  Integrable (fun ω => f (g ω)) π₀

/-- `f`-divergence regularized proxy objective `𝔼_g[U] - β D_f(g ‖ π₀)`. -/
noncomputable def regObj {Ω : Type*} [MeasurableSpace Ω]
    (f : ℝ → ℝ) (π₀ : Measure Ω) (U : Ω → ℝ) (β : ℝ) (g : Ω → ℝ) : ℝ :=
  (∫ ω, g ω * U ω ∂π₀) - β * fDiv f π₀ g

/-- `gStar` maximizes the `β`-regularized objective `regObj f π₀ U β` over admissible densities. -/
def IsRegOptimal {Ω : Type*} [MeasurableSpace Ω]
    (f : ℝ → ℝ) (π₀ : Measure Ω) (U : Ω → ℝ) (β : ℝ) (gStar : Ω → ℝ) : Prop :=
  IsAdmissibleDensity f π₀ U gStar ∧
  ∀ g : Ω → ℝ, IsAdmissibleDensity f π₀ U g →
    regObj f π₀ U β g ≤ regObj f π₀ U β gStar

/-- Expected true utility `𝔼_{g · π₀}[V] = ∫ g(ω) V(ω) dπ₀(ω)`. -/
noncomputable def trueUtility {Ω : Type*} [MeasurableSpace Ω]
    (π₀ : Measure Ω) (V g : Ω → ℝ) : ℝ :=
  ∫ ω, g ω * V ω ∂π₀

/-- **Non-Catastrophic Goodhart**: true expected utility diverges to `+∞` as `β → 0⁺`. -/
def NonCatastrophicGoodhart {Ω : Type*} [MeasurableSpace Ω]
    (π₀ : Measure Ω) (V : Ω → ℝ) (gFam : ℝ → Ω → ℝ) : Prop :=
  Tendsto (fun β => trueUtility π₀ V (gFam β)) (nhdsWithin 0 (Set.Ioi 0)) atTop

/-- **Catastrophic Goodhart**: true expected utility fails to diverge to `+∞` and remains
bounded above as `β → 0⁺` (including divergence to `-∞`). -/
def CatastrophicGoodhart {Ω : Type*} [MeasurableSpace Ω]
    (π₀ : Measure Ω) (V : Ω → ℝ) (gFam : ℝ → Ω → ℝ) : Prop :=
  ∃ M : ℝ, ∀ᶠ β in nhdsWithin (0 : ℝ) (Set.Ioi 0), trueUtility π₀ V (gFam β) ≤ M

/-- Sub-exponential upper tail of the proxy error `X` under `π₀`. -/
def HasSubexpUpperTail {Ω : Type*} [MeasurableSpace Ω]
    (π₀ : Measure Ω) (X : Ω → ℝ) : Prop :=
  ∃ c : ℝ, 0 < c ∧ Integrable (fun ω => Real.exp (c * X ω)) π₀

/-- Nonnegative upper-quadrant tail dependence between `V` and `X` (strictly generalizing
independence of `V` and `X`). -/
def HasNonnegTailAssoc {Ω : Type*} [MeasurableSpace Ω]
    (π₀ : Measure Ω) (V X : Ω → ℝ) : Prop :=
  ∀ v t : ℝ, π₀ {ω | v < V ω} * π₀ {ω | t < X ω} ≤ π₀ {ω | v < V ω ∧ t < X ω}

/-- Conditional proxy-error dominance in the upper tail: low-`V` states have vanishing
conditional probability given arbitrarily large proxy reward `U = V + X > t`. -/
def HasDominatedProxyTail {Ω : Type*} [MeasurableSpace Ω]
    (π₀ : Measure Ω) (V X : Ω → ℝ) : Prop :=
  ∀ M : ℝ,
    Tendsto
      (fun t : ℝ =>
        (π₀ {ω | V ω ≤ M ∧ t < V ω + X ω}).toReal / (π₀ {ω | t < V ω + X ω}).toReal)
      atTop (𝓝 0)

/-- **Dependent-Error `f`-Divergence Goodhart Conjecture**:
For any reference probability space `(Ω, π₀)`, superlinear convex `f`-divergence generator `f`,
and measurable `(V, X)` (without assuming independence) such that `V` is unbounded above, `X`
has sub-exponential upper tails, `(V, X)` has nonnegative upper-tail association, and low-`V`
states vanish in the upper tail of `U = V + X`, every optimal regularized policy family `gFam`
(with integrable true utility) satisfies `NonCatastrophicGoodhart`. -/
theorem main :
    ∀ {Ω : Type*} [MeasurableSpace Ω] (π₀ : Measure Ω) [IsProbabilityMeasure π₀]
      (f : ℝ → ℝ) (V X : Ω → ℝ) (gFam : ℝ → Ω → ℝ),
      IsSuperlinearFDiv f →
      Measurable V → Measurable X →
      Integrable V π₀ → Integrable X π₀ →
      (∀ t : ℝ, 0 < π₀ {ω | t < V ω}) →
      HasSubexpUpperTail π₀ X →
      HasNonnegTailAssoc π₀ V X →
      HasDominatedProxyTail π₀ V X →
      (∀ β : ℝ, 0 < β →
        IsRegOptimal f π₀ (fun ω => V ω + X ω) β (gFam β) ∧
        Integrable (fun ω => gFam β ω * V ω) π₀) →
      NonCatastrophicGoodhart π₀ V gFam := by
  sorry

/-- Finite `n`-sample empirical proxy reward `(1 / n) ∑_{i=1}^n u_i(ω)`. -/
noncomputable def empProxy {Ω : Type*} {n : ℕ} (u : Fin n → Ω → ℝ) (ω : Ω) : ℝ :=
  (∑ i : Fin n, u i ω) / (n : ℝ)

/-- Policy density `gStar` maximizing expected proxy reward `U` subject to `f`-divergence
capability budget `D_f(g ‖ π₀) ≤ B`. -/
def IsBudgetOptimal {Ω : Type*} [MeasurableSpace Ω]
    (f : ℝ → ℝ) (π₀ : Measure Ω) (U : Ω → ℝ) (B : ℝ) (gStar : Ω → ℝ) : Prop :=
  IsAdmissibleDensity f π₀ U gStar ∧
  fDiv f π₀ gStar ≤ B ∧
  ∀ g : Ω → ℝ, IsAdmissibleDensity f π₀ U g → fDiv f π₀ g ≤ B →
    (∫ ω, g ω * U ω ∂π₀) ≤ (∫ ω, gStar ω * U ω ∂π₀)

/-- **Goodhart–Campbell Capability Threshold Conjecture (`B*`, Wang & Huang, Mar 2026)**:
Consider a finite `n`-sample empirical proxy `U_n = empProxy u` under a strictly convex
superlinear `f`-divergence constraint `D_f(g ‖ π₀) ≤ B`. When true utility `V = φ ∘ U_n` is a
concave coupling of the empirical proxy that is locally positively correlated with `U_n` under
`π₀` (`Cov_{π₀}(V, U_n) > 0`), yet degrades strictly below baseline `𝔼_{π₀}[V]` in the upper
tail of `U_n`, there exists a sharp capability threshold `B* > 0` such that:
- for `0 < B < B*`, every budget-`B` proxy-optimal policy strictly improves true utility above
  baseline; and
- for `B* < B`, every budget-`B` proxy-optimal policy degrades true utility strictly below
  baseline. -/
theorem goodhart_campbell_threshold :
    ∀ {Ω : Type*} [MeasurableSpace Ω] (π₀ : Measure Ω) [IsProbabilityMeasure π₀]
      (f : ℝ → ℝ) (n : ℕ), 1 ≤ n →
    ∀ (u : Fin n → Ω → ℝ) (φ : ℝ → ℝ),
      StrictConvexOn ℝ (Set.Ici 0) f →
      IsSuperlinearFDiv f →
      (∀ i : Fin n, Measurable (u i)) →
      ConcaveOn ℝ Set.univ φ →
      let U := empProxy u
      let V := fun ω => φ (U ω)
      let baseV := ∫ ω, V ω ∂π₀
      let baseU := ∫ ω, U ω ∂π₀
      Integrable U π₀ →
      Integrable V π₀ →
      Integrable (fun ω => (V ω - baseV) * (U ω - baseU)) π₀ →
      0 < ∫ ω, (V ω - baseV) * (U ω - baseU) ∂π₀ →
      (∃ uHi : ℝ, 0 < π₀ {ω | uHi < U ω} ∧ ∀ z : ℝ, uHi < z → φ z < baseV) →
      ∃ Bstar : ℝ, 0 < Bstar ∧
        (∀ B : ℝ, 0 < B → B < Bstar →
          ∀ g : Ω → ℝ, IsBudgetOptimal f π₀ U B g →
            Integrable (fun ω => g ω * V ω) π₀ →
            baseV < trueUtility π₀ V g) ∧
        (∀ B : ℝ, Bstar < B →
          ∀ g : Ω → ℝ, IsBudgetOptimal f π₀ U B g →
            Integrable (fun ω => g ω * V ω) π₀ →
            trueUtility π₀ V g < baseV) := by
  sorry

end MLOpen.GoodhartCampbell
