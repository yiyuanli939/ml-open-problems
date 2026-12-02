import Mathlib

/-!
# Exact Minimax Exponent of Sequential `ℓ₁`-Calibration

Sources:
- D. P. Foster and R. V. Vohra, "Asymptotic Calibration", Biometrika 85(2):379–390, 1998.
- M. Qiao and G. Valiant, "Stronger Calibration Lower Bounds via Sidestepping",
  STOC 2021, arXiv:2102.07067.
- Y. Dagan, C. Daskalakis, M. Fishelson, and N. Golowich,
  "Breaking the `T^{2/3}` Barrier for Sequential Calibration",
  STOC 2025, arXiv:2406.13668.
- Y. Dai and M. Fishelson, "Improved Upper Bounds for Sequential `ℓ₁`-Calibration",
  Oct 2026, arXiv:2610.07623.

Setting:
In the `T`-round sequential binary forecasting game, at each round `t = 0, …, T - 1`:
1. Based on the past transcript `h`, a randomized forecaster `F` selects a finitely
   supported probability distribution `d_t = F(h)` over `[0, 1]`.
2. Simultaneously (before `p_t ~ d_t` is drawn), an adversary chooses an outcome
   `y_t ∈ {0, 1}`. An *adaptive* adversary may choose `y_t = A(h)` depending on the
   past transcript `h` (and knowledge of `F`), whereas an *oblivious* adversary commits
   to a fixed sequence `y : Fin T → Bool` before round 0.
3. The prediction `p_t` is sampled from `d_t` and `(p_t, y_t)` is appended to `h`.

For a realized transcript `tr`, the cumulative `ℓ₁`-calibration error is
  `CalErr(tr) = ∑_{v ∈ [0, 1]} |∑_{t : p_t = v} (y_t - p_t)|`.

Let `V_adap(T)` and `V_obliv(T)` denote the minimax expected cumulative `ℓ₁`-calibration
errors against adaptive and oblivious adversaries, and let `α*_adap` and `α*_obliv` be
their asymptotic minimax exponents:
  `α* = inf { α ∈ ℝ | ∃ C > 0, ∀ T ≥ 1, V(T) ≤ C · T^α }`.

Known bounds (verified Dec 2026):
  `0.54389 ≤ α*_obliv ≤ α*_adap ≤ 0.662942288`.

Open Problem (`main`):
Determine whether oblivious and adaptive sequential `ℓ₁`-calibration share the exact
same asymptotic minimax exponent: `α*_obliv = α*_adap`.
-/

namespace MLOpen.SequentialL1Calibration

open Classical

/-- A finitely supported probability distribution on `[0, 1] ⊂ ℝ`. -/
structure ProbDist where
  support : Finset ℝ
  prob : ℝ → ℝ
  mem_Icc : ∀ p ∈ support, p ∈ Set.Icc (0 : ℝ) 1
  nonneg : ∀ p ∈ support, 0 ≤ prob p
  sum_one : ∑ p ∈ support, prob p = 1

/-- A randomized sequential forecaster mapping the past transcript (most recent round
first) to a finitely supported probability distribution on `[0, 1]`. -/
abbrev Forecaster : Type := List (ℝ × Bool) → ProbDist

/-- A deterministic adaptive adversary mapping the past transcript to the next binary
outcome `y_t ∈ Bool`. (By linearity of expectation over finite game trees, allowing
randomized adversaries does not change the minimax value against a fixed forecaster.) -/
abbrev AdaptiveAdv : Type := List (ℝ × Bool) → Bool

/-- Embed an oblivious adversary `y : Fin T → Bool` (which commits to all `T` outcomes
before round 0) as an adaptive adversary that ignores past predictions. -/
def obliviousToAdaptive (T : ℕ) (y : Fin T → Bool) : AdaptiveAdv :=
  fun h => if hlt : h.length < T then y ⟨h.length, hlt⟩ else false

/-- Exact cumulative `ℓ₁`-calibration error of a transcript `tr`:
`∑_{v ∈ vals(tr)} |∑_{i : p_i = v} (1_{y_i} - p_i)|`. -/
noncomputable def calErr (tr : List (ℝ × Bool)) : ℝ :=
  let vals : Finset ℝ := Finset.univ.image (fun i : Fin tr.length => (tr.get i).1)
  ∑ v ∈ vals,
    |∑ i ∈ Finset.univ.filter (fun i : Fin tr.length => (tr.get i).1 = v),
      ((if (tr.get i).2 then (1 : ℝ) else 0) - (tr.get i).1)|

/-- Expected cumulative `ℓ₁`-calibration error after `rem` remaining rounds starting
from history `h`, under forecaster `F` and adaptive adversary `A`. -/
noncomputable def expectedCalErrAux (F : Forecaster) (A : AdaptiveAdv) :
    ℕ → List (ℝ × Bool) → ℝ
  | 0, h => calErr h
  | rem + 1, h =>
      let d := F h
      let y := A h
      ∑ p ∈ d.support, d.prob p * expectedCalErrAux F A rem ((p, y) :: h)

/-- Expected cumulative `ℓ₁`-calibration error of forecaster `F` against adaptive
adversary `A` over `T` rounds starting from the empty transcript. -/
noncomputable def expectedCalErr (F : Forecaster) (A : AdaptiveAdv) (T : ℕ) : ℝ :=
  expectedCalErrAux F A T []

/-- Minimax expected cumulative `ℓ₁`-calibration error over `T` rounds against
adaptive adversaries: `V_adap(T) = inf_F sup_A E[CalErr_T(F, A)]`. -/
noncomputable def minimaxAdap (T : ℕ) : ℝ :=
  sInf (Set.range (fun F : Forecaster =>
    sSup (Set.range (fun A : AdaptiveAdv => expectedCalErr F A T))))

/-- Minimax expected cumulative `ℓ₁`-calibration error over `T` rounds against
oblivious adversaries: `V_obliv(T) = inf_F sup_{y ∈ {0,1}^T} E[CalErr_T(F, y)]`. -/
noncomputable def minimaxObliv (T : ℕ) : ℝ :=
  sInf (Set.range (fun F : Forecaster =>
    sSup (Set.range (fun y : Fin T → Bool =>
      expectedCalErr F (obliviousToAdaptive T y) T))))

/-- Asymptotic minimax exponent against adaptive adversaries:
`α*_adap = inf { α ∈ ℝ | ∃ C > 0, ∀ T ≥ 1, V_adap(T) ≤ C · T^α }`. -/
noncomputable def alphaAdap : ℝ :=
  sInf {α : ℝ | ∃ C : ℝ, 0 < C ∧ ∀ T : ℕ, 1 ≤ T → minimaxAdap T ≤ C * (T : ℝ) ^ α}

/-- Asymptotic minimax exponent against oblivious adversaries:
`α*_obliv = inf { α ∈ ℝ | ∃ C > 0, ∀ T ≥ 1, V_obliv(T) ≤ C · T^α }`. -/
noncomputable def alphaObliv : ℝ :=
  sInf {α : ℝ | ∃ C : ℝ, 0 < C ∧ ∀ T : ℕ, 1 ≤ T → minimaxObliv T ≤ C * (T : ℝ) ^ α}

/-- **Adaptive vs. Oblivious Sequential `ℓ₁`-Calibration Exponent Conjecture**:
The asymptotic minimax exponents of cumulative `ℓ₁`-calibration error against oblivious
and adaptive adversaries coincide (`α*_obliv = α*_adap`). -/
theorem main : alphaObliv = alphaAdap := by
  sorry

end MLOpen.SequentialL1Calibration
