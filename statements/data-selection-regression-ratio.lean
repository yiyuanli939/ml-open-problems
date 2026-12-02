import Mathlib

/-!
# Exact Extremal Data-Selection Ratio for Unweighted Mean Estimation in ℝ^d (d ≥ 3)

Sources:
- S. Hanneke, S. Moran, A. Shlimovich, and A. Yehudayoff,
  "Open Problem: Data Selection for Regression Tasks",
  COLT 2025, PMLR Vol. 291, pp. 6225–6229 (2025).
- Companion paper: "Data Selection for ERMs", arXiv:2504.14572 (2025).

Setting:
Given a finite dataset `D = (z₁, …, z_N)` in `ℝ^d` (`N ≥ 1`), define the squared loss
`L_D(h) = (1 / N) ∑_i ‖h - z_i‖²` and optimal loss `L_D* = L_D(μ(D))` at the empirical mean
`μ(D) = (1 / N) ∑_i z_i`. Given a selection budget `n ≥ 1`, let `L_D*(n)` be the minimum of
`L_D((1 / n) ∑_{j=1}^n z_{ι(j)})` over all `n`-point multisubsets `ι : Fin n → Fin N`
(selection with replacement), and let `F(d, n) = sup_{D : L_D* > 0} L_D*(n) / L_D*`.

Known (verified Dec 2026):
- Random sampling upper bound: `F(d, n) ≤ 1 + 1 / n` for all `d, n ≥ 1`.
- `d = 1`: `F(1, n) = 2n / (2n - 1)` (Hanneke et al., COLT 2025).
- `d = 2`: `F(2, n) = 2n / (2n - 1)` for all `n ≥ 2` (Petkov, Nov 2026).

Open Problem (Dec 2026):
Determine the exact value of `F(d, n)` for `d ≥ 3, n ≥ 2` — and in particular whether
`F(3, 2)` strictly exceeds `4 / 3 = 2·2 / (2·2 - 1)` (testing the `d ≥ 3` separation).
-/

namespace MLOpen.DataSelectionMeanRatio

/-- Squared Euclidean distance `‖u - v‖²` on `ℝ^d`. -/
def sqDist {d : ℕ} (u v : Fin d → ℝ) : ℝ :=
  ∑ a : Fin d, (u a - v a) ^ 2

/-- Empirical mean `(1 / N) ∑_i z_i` of `N` points in `ℝ^d`. -/
noncomputable def empMean {d N : ℕ} (z : Fin N → Fin d → ℝ) : Fin d → ℝ :=
  fun a => (∑ i : Fin N, z i a) / (N : ℝ)

/-- Mean squared loss `L_D(h) = (1 / N) ∑_i ‖h - z_i‖²`. -/
noncomputable def meanLoss {d N : ℕ} (z : Fin N → Fin d → ℝ) (h : Fin d → ℝ) : ℝ :=
  (∑ i : Fin N, sqDist h (z i)) / (N : ℝ)

/-- Optimal population loss `L_D* = L_D(μ(D))`. -/
noncomputable def optLoss {d N : ℕ} (z : Fin N → Fin d → ℝ) : ℝ :=
  meanLoss z (empMean z)

/-- A dataset `z` admits an `n`-point selection achieving ratio at most `c`. -/
def AchievesRatio {d N : ℕ} (n : ℕ) (z : Fin N → Fin d → ℝ) (c : ℝ) : Prop :=
  ∃ ι : Fin n → Fin N,
    meanLoss z (empMean (fun j => z (ι j))) ≤ c * optLoss z

/-- **COLT 2025 Open Problem (Sharpness of `2n/(2n-1)` in `d = 3`, minimal case `n = 2`)**:
Either `F(3, 2) = 4 / 3` (every finite multiset in `ℝ³` admits a 2-point selection with
loss ratio `≤ 4/3`) or there exists a finite multiset in `ℝ³` with `L_D* > 0` strictly
exceeding `4 / 3`. Here `main` asks whether the universal `d = 1, 2` bound `2n / (2n - 1)`
extends to `d = 3, n = 2` (prove `main` to establish `F(3, 2) = 4/3`, or disprove `main`
to establish strict dimension separation `F(3, 2) > 4/3`). -/
theorem main :
    ∀ N : ℕ, 1 ≤ N →
    ∀ z : Fin N → Fin 3 → ℝ,
      0 < optLoss z →
      AchievesRatio 2 z (4 / 3 : ℝ) := by
  sorry

end MLOpen.DataSelectionMeanRatio
