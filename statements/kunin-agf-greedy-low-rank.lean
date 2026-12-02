import Mathlib

/-!
# Alternating Gradient Flows Conjecture for Non-Commuting Two-Layer Linear Networks

Source: D. Kunin, G. L. Marchetti, F. Chen, D. Karkada, J. B. Simon, M. R. DeWeese,
S. Ganguli, and N. Miolane, "Alternating Gradient Flows: A Theory of Feature Learning
in Two-Layer Neural Networks", NeurIPS 2025 (arXiv:2506.06489), Conjecture 4.1.

Setting:
Consider a two-layer linear neural network `M = A W` (`A ∈ ℝ^{d_y × h}`, `W ∈ ℝ^{h × d_x}`)
with overparameterized hidden width `h ≥ min(d_x, d_y)` minimizing the quadratic population
loss
  `L(A, W) = (1/2) tr((A W - B) Σ_{xx} (A W - B)ᵀ)`,
where `Σ_{xx} ∈ ℝ^{d_x × d_x}` is symmetric positive definite and `B ∈ ℝ^{d_y × d_x}` is the
target map, WITHOUT assuming that `Σ_{xx}` commutes with `(B Σ_{xx})ᵀ (B Σ_{xx})`.

Under gradient flow from vanishing initialization `(A_α(0), W_α(0)) = (α A₀, α W₀)`:
  `dA_α/dt = (B - A_α W_α) Σ_{xx} W_αᵀ`,
  `dW_α/dt = A_αᵀ (B - A_α W_α) Σ_{xx}`.

Discrete Alternating Gradient Flow (AGF) sequence `(M_k, τ_k)` for `0 ≤ k ≤ r = rank(B)`:
- `M_0 = 0`, `τ_0 = 0`, `M_r = B`.
- For each `0 ≤ k ≤ r`, `M_k` is the unique global minimizer of `L(M)` over matrices of
  rank at most `k` (equivalently, the truncated rank-`k` SVD of the whitened target
  `B Σ_{xx}^{1/2}`, right-multiplied by `Σ_{xx}^{-1/2}`).
- Letting `G_j = -∇_M L(M_j) = (B - M_j) Σ_{xx}` denote the residual loss gradient at
  plateau `j`, and `σ_m(G_j)` its `(m+1)`-st largest singular value (`m = 0, 1, …`),
  the jump times `0 = τ_0 < τ_1 < ⋯ < τ_r` are uniquely determined by the recursive
  dormant-subspace escape condition
    `∑_{j=0}^{k-1} σ_{k - 1 - j}(G_j) (τ_{j+1} - τ_j) = 1`  for `1 ≤ k ≤ r`.
  (In the commuting case `Σ_{xx} = I`, `σ_{k-1-j}(G_j) = σ_{k-1}(B)`, recovering `τ_k = 1 / σ_{k-1}(B)`.)

Conjecture 4.1 (Kunin et al., NeurIPS 2025):
For generic initializations `(A₀, W₀)` (outside a Lebesgue-null set `Z`), the
logarithmically time-rescaled gradient flow converges as `α → 0⁺` to the discrete
rank-1-at-a-time AGF sequence:
  `lim_{α → 0⁺} A_α(τ log(1/α)) W_α(τ log(1/α)) = M_k`   for all `τ ∈ (τ_k, τ_{k+1})`,
and converges to `B` for all `τ > τ_r`.
-/

namespace MLOpen.KuninAGF

open Filter Topology MeasureTheory Matrix
open scoped Matrix.Norms.Frobenius

/-- Quadratic population loss `L(M) = (1/2) tr((M - B) Σ_{xx} (M - B)ᵀ)`. -/
noncomputable def quadLoss {d_y d_x : ℕ}
    (Sxx : Matrix (Fin d_x) (Fin d_x) ℝ)
    (B M : Matrix (Fin d_y) (Fin d_x) ℝ) : ℝ :=
  (1 / 2 : ℝ) * ((M - B) * Sxx * (M - B)ᵀ).trace

/-- Negative loss gradient with respect to the product matrix `M`:
`-∇_M L(M) = (B - M) Σ_{xx}`. -/
def negGradM {d_y d_x : ℕ}
    (Sxx : Matrix (Fin d_x) (Fin d_x) ℝ)
    (B M : Matrix (Fin d_y) (Fin d_x) ℝ) : Matrix (Fin d_y) (Fin d_x) ℝ :=
  (B - M) * Sxx

/-- Gradient flow vector field for `A`: `-∇_A L(A, W) = (B - A W) Σ_{xx} Wᵀ`. -/
def gfRhsA {d_y h d_x : ℕ}
    (Sxx : Matrix (Fin d_x) (Fin d_x) ℝ)
    (B : Matrix (Fin d_y) (Fin d_x) ℝ)
    (A : Matrix (Fin d_y) (Fin h) ℝ)
    (W : Matrix (Fin h) (Fin d_x) ℝ) : Matrix (Fin d_y) (Fin h) ℝ :=
  negGradM Sxx B (A * W) * Wᵀ

/-- Gradient flow vector field for `W`: `-∇_W L(A, W) = Aᵀ (B - A W) Σ_{xx}`. -/
def gfRhsW {d_y h d_x : ℕ}
    (Sxx : Matrix (Fin d_x) (Fin d_x) ℝ)
    (B : Matrix (Fin d_y) (Fin d_x) ℝ)
    (A : Matrix (Fin d_y) (Fin h) ℝ)
    (W : Matrix (Fin h) (Fin d_x) ℝ) : Matrix (Fin h) (Fin d_x) ℝ :=
  Aᵀ * negGradM Sxx B (A * W)

/-- `(A, W)` solves the two-layer linear network gradient flow ODE on `[0, ∞)`. -/
def IsGradientFlow {d_y h d_x : ℕ}
    (Sxx : Matrix (Fin d_x) (Fin d_x) ℝ)
    (B : Matrix (Fin d_y) (Fin d_x) ℝ)
    (A : ℝ → Matrix (Fin d_y) (Fin h) ℝ)
    (W : ℝ → Matrix (Fin h) (Fin d_x) ℝ) : Prop :=
  ∀ t : ℝ, 0 ≤ t →
    HasDerivAt A (gfRhsA Sxx B (A t) (W t)) t ∧
    HasDerivAt W (gfRhsW Sxx B (A t) (W t)) t

/-- The Gram matrix `Gᵀ G` is real symmetric (Hermitian). -/
lemma gram_isHermitian {d_y d_x : ℕ} (G : Matrix (Fin d_y) (Fin d_x) ℝ) :
    (Gᵀ * G).IsHermitian := by
  simp [Matrix.IsHermitian]

/-- The `(m + 1)`-st largest singular value `σ_m(G)` (`0`-indexed) of `G ∈ ℝ^{d_y × d_x}`,
defined via the descending eigenvalues of the symmetric Gram matrix `Gᵀ G`. -/
noncomputable def singularValue {d_y d_x : ℕ}
    (G : Matrix (Fin d_y) (Fin d_x) ℝ) (m : ℕ) : ℝ :=
  if hm : m < d_x then
    Real.sqrt (max 0 ((gram_isHermitian G).eigenvalues₀ ⟨m, by simpa using hm⟩))
  else
    0

/-- `M` is the unique global minimizer of `quadLoss Sxx B` among matrices of rank at most `k`. -/
def IsUniqueRankKMinimizer {d_y d_x : ℕ}
    (Sxx : Matrix (Fin d_x) (Fin d_x) ℝ)
    (B : Matrix (Fin d_y) (Fin d_x) ℝ)
    (k : ℕ)
    (M : Matrix (Fin d_y) (Fin d_x) ℝ) : Prop :=
  M.rank ≤ k ∧
    (∀ N : Matrix (Fin d_y) (Fin d_x) ℝ, N.rank ≤ k → quadLoss Sxx B M ≤ quadLoss Sxx B N) ∧
    (∀ N : Matrix (Fin d_y) (Fin d_x) ℝ, N.rank ≤ k → quadLoss Sxx B N ≤ quadLoss Sxx B M → N = M)

/-- The discrete Alternating Gradient Flow (AGF) sequence `(M_k, τ_k)` (`0 ≤ k ≤ r = rank(B)`):
each `M_k` is the unique rank-`≤ k` minimizer of the quadratic loss, each residual gradient
`G_j = (B - M_j) Σ_{xx}` has distinct positive nonzero singular values, and the jump times
`0 = τ_0 < τ_1 < ⋯ < τ_r` satisfy the recursive dormant-subspace escape identity
`∑_{j=0}^{k-1} σ_{k-1-j}(G_j) (τ_{j+1} - τ_j) = 1`. -/
def IsAGFSequence {d_y d_x : ℕ}
    (Sxx : Matrix (Fin d_x) (Fin d_x) ℝ)
    (B : Matrix (Fin d_y) (Fin d_x) ℝ)
    (r : ℕ)
    (M : ℕ → Matrix (Fin d_y) (Fin d_x) ℝ)
    (τ : ℕ → ℝ) : Prop :=
  r = B.rank ∧
  M 0 = 0 ∧
  τ 0 = 0 ∧
  M r = B ∧
  (∀ k ≤ r, IsUniqueRankKMinimizer Sxx B k (M k)) ∧
  (∀ j < r,
    0 < singularValue (negGradM Sxx B (M j)) (r - 1 - j) ∧
    ∀ m : ℕ, m + 1 < r - j →
      singularValue (negGradM Sxx B (M j)) (m + 1) <
        singularValue (negGradM Sxx B (M j)) m) ∧
  (∀ k : ℕ, 1 ≤ k → k ≤ r →
    (∑ j ∈ Finset.range k,
      singularValue (negGradM Sxx B (M j)) (k - 1 - j) * (τ (j + 1) - τ j)) = 1) ∧
  (∀ k < r, τ k < τ (k + 1))

/-- **Alternating Gradient Flows Conjecture (Kunin et al., NeurIPS 2025, Conjecture 4.1)**:
For every `d_x, d_y ≥ 1`, overparameterized hidden width `h ≥ min(d_x, d_y)`, symmetric
positive definite `Σ_{xx}`, and target `B` admitting a non-degenerate AGF sequence `(M, τ)`
of length `r = rank(B)`, there exists a Lebesgue-null set `Z` of exceptional initializations
such that for every `(A₀, W₀) ∉ Z`, the logarithmically rescaled gradient flow product
`A_α(s log(1/α)) W_α(s log(1/α))` converges as `α → 0⁺` to `M_k` on every plateau
`s ∈ (τ_k, τ_{k+1})` (`0 ≤ k < r`) and to `B` for every `s > τ_r`. -/
theorem main :
    ∀ d_x d_y h : ℕ, 1 ≤ d_x → 1 ≤ d_y → min d_x d_y ≤ h →
    ∀ Sxx : Matrix (Fin d_x) (Fin d_x) ℝ, Sxx.PosDef →
    ∀ B : Matrix (Fin d_y) (Fin d_x) ℝ,
    ∀ (r : ℕ) (M : ℕ → Matrix (Fin d_y) (Fin d_x) ℝ) (τ : ℕ → ℝ),
      IsAGFSequence Sxx B r M τ →
    ∃ Z : Set ((Fin d_y → Fin h → ℝ) × (Fin h → Fin d_x → ℝ)),
      volume Z = 0 ∧
      ∀ (A₀ : Matrix (Fin d_y) (Fin h) ℝ) (W₀ : Matrix (Fin h) (Fin d_x) ℝ),
        (fun i j => A₀ i j, fun i j => W₀ i j) ∉ Z →
        ∀ (A : ℝ → ℝ → Matrix (Fin d_y) (Fin h) ℝ)
          (W : ℝ → ℝ → Matrix (Fin h) (Fin d_x) ℝ),
          (∀ α : ℝ, 0 < α →
            IsGradientFlow Sxx B (A α) (W α) ∧
            A α 0 = α • A₀ ∧ W α 0 = α • W₀) →
          (∀ k < r, ∀ s ∈ Set.Ioo (τ k) (τ (k + 1)),
            Tendsto
              (fun α : ℝ => A α (s * Real.log (1 / α)) * W α (s * Real.log (1 / α)))
              (nhdsWithin 0 (Set.Ioi 0)) (𝓝 (M k))) ∧
          (∀ s : ℝ, τ r < s →
            Tendsto
              (fun α : ℝ => A α (s * Real.log (1 / α)) * W α (s * Real.log (1 / α)))
              (nhdsWithin 0 (Set.Ioi 0)) (𝓝 B)) := by
  sorry

end MLOpen.KuninAGF
