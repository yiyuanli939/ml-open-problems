import Mathlib

/-!
# The Post-2025 ReLU Depth Lower Bound Frontier (Two-Hidden-Layer CPWL Universality)

Sources:
- Origin & reduction: C. Hertrich, A. Basu, M. Di Summa, and M. Skutella,
  "Towards Lower Bounds on the Depth of ReLU Neural Networks",
  NeurIPS 2021 / SIAM J. Discrete Math. 37 (2023), arXiv:2105.14835.
- 2025 disproof of the `⌈log₂(n+1)⌉` conjecture: E. Bakaev, F. Brunck, C. Hertrich,
  J. Stade, and A. Yehudayoff, "Better Neural Network Expressivity: Subdividing the Simplex",
  STOC 2026, arXiv:2505.14338 (proved `MAX₅ ∈ ReLU₅(2)` and `⌈log₃(n-1)⌉ + 1` suffices).
- 2026 frontier: K. Rueß et al., "Shallower ReLU Network Representations via Exact Linear Algebra",
  July 2026, arXiv:2607.21651 (proved `MAX_n ∈ ReLU_n(2)` for all `n ≤ 12` with rational weights);
  D. Myrisiotis, Oct 2026, arXiv:2610.04256 (hand-checkable proof for `n = 6`).

Open Frontier (verified Dec 2026):
For unconstrained real weights (or rational weights with unbounded denominators), NO lower
bound exceeding 2 hidden layers is known for ANY `n`!
- `main` (Weak Frontier): Does there exist `n ≥ 1` such that `F_n(x) = max(0, x₁, …, x_n)`
  cannot be represented exactly by a 2-hidden-layer real ReLU network? (Open starting at `n = 13`.)
- `unbounded_depth` (Strong Frontier): Does the minimum hidden depth required for `F_n`
  diverge to `∞` as `n → ∞`?
-/

namespace MLOpen.ReLUTwoLayerUniversality

/-- Coordinatewise ReLU activation `max 0 x`. -/
def reluVec {m : ℕ} (v : Fin m → ℝ) : Fin m → ℝ :=
  fun i => max 0 (v i)

/-- Affine transformation `x ↦ W x + b` from `ℝ^d` to `ℝ^m`. -/
def affineLayer {d m : ℕ} (W : Matrix (Fin m) (Fin d) ℝ) (b : Fin m → ℝ)
    (x : Fin d → ℝ) : Fin m → ℝ :=
  W.mulVec x + b

/-- Inductive definition of functions `ℝ^n → ℝ^m` computable by a real-weighted feedforward
ReLU neural network with `k` hidden layers (of arbitrary finite widths). -/
inductive ReLUNet : (k n m : ℕ) → ((Fin n → ℝ) → (Fin m → ℝ)) → Prop
  | affine {n m : ℕ} (W : Matrix (Fin m) (Fin n) ℝ) (b : Fin m → ℝ) :
      ReLUNet 0 n m (affineLayer W b)
  | layer {k n w m : ℕ} (W : Matrix (Fin w) (Fin n) ℝ) (b : Fin w → ℝ)
      {g : (Fin w → ℝ) → (Fin m → ℝ)} (hg : ReLUNet k w m g) :
      ReLUNet (k + 1) n m (fun x => g (reluVec (affineLayer W b x)))

/-- The target function `F_n(x) = max(0, x₁, …, x_n)` as a 1-output function `ℝ^n → ℝ^1`. -/
def maxZeroVec (n : ℕ) (x : Fin n → ℝ) : Fin 1 → ℝ :=
  fun _ => Finset.univ.fold max (0 : ℝ) x

/-- **Weak Frontier (Depth-2 Non-Universality, open starting at `n = 13`)**:
There exists `n ≥ 1` such that `F_n(x) = max(0, x₁, …, x_n)` is NOT representable
by any 2-hidden-layer real-weighted ReLU network. -/
theorem main :
    ∃ n : ℕ, 1 ≤ n ∧ ¬ ReLUNet 2 n 1 (maxZeroVec n) := by
  sorry

/-- **Strong Frontier (Unbounded Depth)**:
For every fixed hidden depth `k`, there exists `n ≥ 1` such that `F_n` cannot be
represented by a `k`-hidden-layer real-weighted ReLU network. -/
theorem unbounded_depth :
    ∀ k : ℕ, ∃ n : ℕ, 1 ≤ n ∧ ¬ ReLUNet k n 1 (maxZeroVec n) := by
  sorry

end MLOpen.ReLUTwoLayerUniversality
