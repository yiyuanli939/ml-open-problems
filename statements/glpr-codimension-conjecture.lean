import Mathlib

/-!
# The Codimension Conjecture for LayerNorm-Free Self-Attention Dynamics

Source: B. Geshkovski, C. Letrouit, Y. Polyanskiy, and P. Rigollet,
"The Emergence of Clusters in Self-Attention Dynamics", NeurIPS 2023 (arXiv:2305.05465),
Conjecture 4.3; and "A Mathematical Perspective on Transformers",
Bull. Amer. Math. Soc. 2025 (arXiv:2312.10794).

Setting:
Consider `n ≥ 1` tokens `x₁(t), …, x_n(t) ∈ ℝ^d` (`d ≥ 1`) evolving under the
LayerNorm-free continuous-time self-attention ODE with query, key, and value matrices
`Q, K, V ∈ ℝ^{d × d}`:
  `ẋ_i(t) = ∑_{j=1}^n p_{ij}(x(t)) V x_j(t)`,
where
  `p_{ij}(x) = exp(⟨Q x_i, K x_j⟩) / ∑_{l=1}^n exp(⟨Q x_i, K x_l⟩)`.

Define the rescaled trajectories `z_i(t) = exp(-t V) x_i(t)`, and let `k` be the number of
complex eigenvalues of `V` (counted with algebraic multiplicity) satisfying `Re(λ) > 0`.

Known (Geshkovski, Letrouit, Polyanskiy & Rigollet, NeurIPS 2023, Theorem 4.2):
The case `k = 1` holds generically (when `V` has a unique simple real dominant eigenvalue).

Conjecture 4.3 (Codimension Conjecture, open for all `k ≥ 2`):
For every `d ≥ 1`, `n ≥ 1`, and `1 ≤ k ≤ d`, outside a Lebesgue-null exceptional set of
tuples `(Q, K, V, x₀)`, whenever `V` has `k` eigenvalues with strictly positive real part,
there exist three nonempty parallel affine subspaces `H₁, H₂, H₃ ⊂ ℝ^d` of codimension `k`
such that for every token `i`,
  `lim_{t → ∞} min_{m ∈ {1, 2, 3}} dist(z_i(t), H_m) = 0`.
-/

namespace MLOpen.GLPRCodimension

open Filter Topology MeasureTheory

/-- View a real `d × d` matrix as a linear endomorphism of `EuclideanSpace ℝ (Fin d)`. -/
noncomputable def matLin {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    EuclideanSpace ℝ (Fin d) →ₗ[ℝ] EuclideanSpace ℝ (Fin d) :=
  (WithLp.linearEquiv 2 ℝ (Fin d → ℝ)).symm.toLinearMap.comp
    ((Matrix.toLin' A).comp (WithLp.linearEquiv 2 ℝ (Fin d → ℝ)).toLinearMap)

/-- View a real `d × d` matrix as a continuous linear endomorphism of
`EuclideanSpace ℝ (Fin d)`. -/
noncomputable def matCLM {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) :
    EuclideanSpace ℝ (Fin d) →L[ℝ] EuclideanSpace ℝ (Fin d) :=
  (matLin A).toContinuousLinearMap

/-- Softmax self-attention weight `p_{ij}(x) = exp(⟨Q x_i, K x_j⟩) / ∑_l exp(⟨Q x_i, K x_l⟩)`. -/
noncomputable def attnWeight {d n : ℕ}
    (Q K : Matrix (Fin d) (Fin d) ℝ)
    (x : Fin n → EuclideanSpace ℝ (Fin d)) (i j : Fin n) : ℝ :=
  Real.exp (inner ℝ (matCLM Q (x i)) (matCLM K (x j))) /
    ∑ l : Fin n, Real.exp (inner ℝ (matCLM Q (x i)) (matCLM K (x l)))

/-- Right-hand side of the LayerNorm-free continuous-time self-attention ODE:
`(rhsSA Q K V x)_i = ∑_j p_{ij}(x) V x_j`. -/
noncomputable def rhsSA {d n : ℕ}
    (Q K V : Matrix (Fin d) (Fin d) ℝ)
    (x : Fin n → EuclideanSpace ℝ (Fin d)) :
    Fin n → EuclideanSpace ℝ (Fin d) :=
  fun i => ∑ j : Fin n, attnWeight Q K x i j • matCLM V (x j)

/-- `x : ℝ → Fin n → EuclideanSpace ℝ (Fin d)` is a global forward solution of the
LayerNorm-free self-attention ODE on `[0, ∞)`. -/
def IsSolution {d n : ℕ}
    (Q K V : Matrix (Fin d) (Fin d) ℝ)
    (x : ℝ → Fin n → EuclideanSpace ℝ (Fin d)) : Prop :=
  ∀ t : ℝ, 0 ≤ t →
    HasDerivWithinAt x (rhsSA Q K V (x t)) (Set.Ici 0) t

/-- Rescaled token trajectory `z_i(t) = exp(-t V) x_i(t)`. -/
noncomputable def rescaled {d n : ℕ}
    (V : Matrix (Fin d) (Fin d) ℝ)
    (x : ℝ → Fin n → EuclideanSpace ℝ (Fin d))
    (t : ℝ) (i : Fin n) : EuclideanSpace ℝ (Fin d) :=
  (NormedSpace.exp (-t • matCLM V)) (x t i)

/-- Number of complex eigenvalues of `V` (counted with algebraic multiplicity via the roots
of its characteristic polynomial over `ℂ`) having strictly positive real part `Re(λ) > 0`. -/
noncomputable def posReEigCount {d : ℕ} (V : Matrix (Fin d) (Fin d) ℝ) : ℕ :=
  open Classical in
  ((V.map (algebraMap ℝ ℂ)).charpoly.roots.filter (fun lam : ℂ => 0 < lam.re)).card

/-- `H₁, H₂, H₃` are three nonempty parallel affine subspaces of `ℝ^d` of codimension `k`. -/
def IsParallelCodimTriple {d : ℕ} (k : ℕ)
    (H₁ H₂ H₃ : AffineSubspace ℝ (EuclideanSpace ℝ (Fin d))) : Prop :=
  (H₁ : Set (EuclideanSpace ℝ (Fin d))).Nonempty ∧
  (H₂ : Set (EuclideanSpace ℝ (Fin d))).Nonempty ∧
  (H₃ : Set (EuclideanSpace ℝ (Fin d))).Nonempty ∧
  H₁.direction = H₂.direction ∧
  H₂.direction = H₃.direction ∧
  Module.finrank ℝ H₁.direction + k = d

/-- Minimum Euclidean distance from `z` to the three affine subspaces `H₁, H₂, H₃`. -/
noncomputable def minDist3 {d : ℕ}
    (z : EuclideanSpace ℝ (Fin d))
    (H₁ H₂ H₃ : AffineSubspace ℝ (EuclideanSpace ℝ (Fin d))) : ℝ :=
  min (Metric.infDist z (H₁ : Set (EuclideanSpace ℝ (Fin d))))
    (min (Metric.infDist z (H₂ : Set (EuclideanSpace ℝ (Fin d))))
         (Metric.infDist z (H₃ : Set (EuclideanSpace ℝ (Fin d)))))

/-- **GLPR Codimension Conjecture (NeurIPS 2023, Conjecture 4.3; open for `k ≥ 2`)**:
For every `d ≥ 1`, `n ≥ 1`, and `1 ≤ k ≤ d`, there exists a Lebesgue-null set `Z` of
exceptional tuples `(Q, K, V, x₀)` such that for every `(Q, K, V, x₀) ∉ Z` where `V` has
exactly `k` eigenvalues (with algebraic multiplicity) of strictly positive real part,
every global forward solution `x(t)` starting at `x₀` admits three nonempty parallel affine
subspaces `H₁, H₂, H₃ ⊂ ℝ^d` of codimension `k` such that `min_{m ≤ 3} dist(z_i(t), H_m) → 0`
as `t → ∞` for every token `i`. -/
theorem main :
    ∀ d n k : ℕ, 1 ≤ d → 1 ≤ n → 1 ≤ k → k ≤ d →
    ∃ Z : Set ((Fin d → Fin d → ℝ) × (Fin d → Fin d → ℝ) ×
               (Fin d → Fin d → ℝ) × (Fin n → EuclideanSpace ℝ (Fin d))),
      volume Z = 0 ∧
      ∀ (Q K V : Matrix (Fin d) (Fin d) ℝ) (x₀ : Fin n → EuclideanSpace ℝ (Fin d)),
        (fun i j => Q i j, fun i j => K i j, fun i j => V i j, x₀) ∉ Z →
        posReEigCount V = k →
        ∀ x : ℝ → Fin n → EuclideanSpace ℝ (Fin d),
          IsSolution Q K V x → x 0 = x₀ →
          ∃ H₁ H₂ H₃ : AffineSubspace ℝ (EuclideanSpace ℝ (Fin d)),
            IsParallelCodimTriple k H₁ H₂ H₃ ∧
            ∀ i : Fin n,
              Tendsto (fun t : ℝ => minDist3 (rescaled V x t i) H₁ H₂ H₃)
                atTop (𝓝 0) := by
  sorry

end MLOpen.GLPRCodimension
