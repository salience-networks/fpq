import Mathlib

/-!
# 1 × 1 convolutions (GEMMs) on 8-bit multipliers: where a product saving would have to come from (round 19)

A 1 × 1 convolution is a matrix product `y p o = Σ_c x p c * w c o` over pixels `p : Fin M`, input channels
`c : Fin K` and output channels `o : Fin N`. `WrapClass` settles 3 × 3 kernels; this file does the same for
1 × 1 layers, for algorithms `y p o = Σ_k λ_(p,o),k · a_k(x) · b_k(w)` over `ℚ`.

* `gemm_weight_support`: with *any* activation functions `a_k` (wrapped, carried, nonlinear, mixing channels and
  pixels) and linear weight operands `β_k`, each weight entry is read by at least `M` weight operands, so their
  total support is at least `M · (K · N)`, the direct product count.
* `gemm_single_entry`: if every weight operand reads one entry (an int8 operand must, for every int8 weight
  matrix, by `Barrier.operand_l1` on the weight side), then `R ≥ M · (K · N)`: direct is optimal.
* `gemm_channel_local`: with linear activation operands that each read a single input channel (any pixels:
  sums or differences of codes of one channel, wrapped or not) and *any* weight functions, `R ≥ K · (M · N)`.

So an exact saving for a 1 × 1 layer needs, at once, activation operands that mix channels and weight operands
that add several int8 entries, as Strassen's algorithm has (`B₁₁ + B₂₂`, ...). Measured on the deployed GPTQ
codes (round 19, `strassen_w.py`): those weight sums leave int8 in 0.7-1.8 % of entries and in 60-66 % of the
input-channel rows, so the offline split costs more than the one product in eight that Strassen saves.

Both proofs are rank arguments on unit inputs, as in `WrapClass.weight_support`.
-/

open Finset

namespace Gemm

variable {M K N R : ℕ}

/-- The product on unit inputs `x = e_(p', c)`, `w = e_(c, o)` read at output `(p, o)`. -/
lemma unit_rhs1 (p p' : Fin M) (t : Fin K × Fin N) :
    ∑ c : Fin K, (Pi.single (p', t.1) (1 : ℚ) : Fin M × Fin K → ℚ) (p, c) *
      (Pi.single t (1 : ℚ) : Fin K × Fin N → ℚ) (c, t.2) = if p = p' then 1 else 0 := by
  rw [Fintype.sum_eq_single t.1]
  · by_cases hp : p = p' <;> simp [hp]
  · intro c hc
    simp [Prod.ext_iff, hc]

/-- The product on unit inputs `x = e_(p', c)`, `w = e_(c, o')` read at output `(p, o)`. -/
lemma unit_rhs2 (j j' : Fin M × Fin N) (c : Fin K) :
    ∑ c' : Fin K, (Pi.single (j'.1, c) (1 : ℚ) : Fin M × Fin K → ℚ) (j.1, c') *
      (Pi.single (c, j'.2) (1 : ℚ) : Fin K × Fin N → ℚ) (c', j.2) = if j = j' then 1 else 0 := by
  rw [Fintype.sum_eq_single c]
  · rcases j with ⟨p, o⟩
    rcases j' with ⟨p', o'⟩
    by_cases hp : p = p' <;> by_cases ho : o = o' <;> simp [hp, ho]
  · intro c' hc
    simp [hc]

/-- **Weight-side support budget for a 1 × 1 layer.** Whatever the activation operands, every weight entry
`(c, o)` is read by at least `M` linear weight operands. -/
theorem gemm_weight_support
    (a : Fin R → (Fin M × Fin K → ℚ) → ℚ) (β : Fin R → Fin K × Fin N → ℚ)
    (lam : Fin M × Fin N → Fin R → ℚ)
    (hex : ∀ (x : Fin M × Fin K → ℚ) (w : Fin K × Fin N → ℚ) (p : Fin M) (o : Fin N),
      ∑ k, lam (p, o) k * a k x * (β k ⬝ᵥ w) = ∑ c : Fin K, x (p, c) * w (c, o)) :
    M * (K * N) ≤ ∑ k, (univ.filter fun t => β k t ≠ 0).card := by
  have hent : ∀ t : Fin K × Fin N, M ≤ (univ.filter fun k => β k t ≠ 0).card := by
    intro t
    let S := univ.filter fun k => β k t ≠ 0
    let L : Matrix (Fin M) S ℚ := Matrix.of fun p k => lam (p, t.2) k * β k t
    let A : Matrix S (Fin M) ℚ := Matrix.of fun k p' => a k (Pi.single (p', t.1) 1)
    have hLA : L * A = 1 := by
      ext p p'
      have h := hex (Pi.single (p', t.1) 1) (Pi.single t 1) p t.2
      simp only [dotProduct_single, mul_one] at h
      rw [unit_rhs1] at h
      rw [Matrix.mul_apply, Matrix.one_apply]
      simp only [L, A, Matrix.of_apply]
      rw [Finset.sum_coe_sort S (fun k => lam (p, t.2) k * β k t * a k (Pi.single (p', t.1) 1)),
        Finset.sum_filter_of_ne (fun k _ hk => by intro h0; simp [h0] at hk), ← h]
      exact Finset.sum_congr rfl (fun x _ => by ring)
    have h1 := Matrix.rank_mul_le_right L A
    rw [hLA, Matrix.rank_one, Fintype.card_fin] at h1
    exact h1.trans ((Matrix.rank_le_card_height A).trans (Fintype.card_coe S).le)
  calc M * (K * N) = ∑ _t : Fin K × Fin N, M := by simp [mul_comm]
    _ ≤ ∑ t : Fin K × Fin N, (univ.filter fun k => β k t ≠ 0).card :=
        Finset.sum_le_sum fun t _ => hent t
    _ = ∑ k, (univ.filter fun t => β k t ≠ 0).card := by
        simp only [Finset.card_filter]
        exact Finset.sum_comm

/-- **Single-entry weight operands: direct is optimal for a 1 × 1 layer**, whatever the activation operands
do (wraparound, carries, channel mixing). -/
theorem gemm_single_entry
    (a : Fin R → (Fin M × Fin K → ℚ) → ℚ) (β : Fin R → Fin K × Fin N → ℚ)
    (lam : Fin M × Fin N → Fin R → ℚ)
    (hβ : ∀ k, (univ.filter fun t => β k t ≠ 0).card ≤ 1)
    (hex : ∀ (x : Fin M × Fin K → ℚ) (w : Fin K × Fin N → ℚ) (p : Fin M) (o : Fin N),
      ∑ k, lam (p, o) k * a k x * (β k ⬝ᵥ w) = ∑ c : Fin K, x (p, c) * w (c, o)) :
    M * (K * N) ≤ R := by
  calc M * (K * N) ≤ ∑ k, (univ.filter fun t => β k t ≠ 0).card := gemm_weight_support a β lam hex
    _ ≤ ∑ _k : Fin R, 1 := Finset.sum_le_sum fun k _ => hβ k
    _ = R := by simp

/-- **Channel-local activation operands: direct is optimal for a 1 × 1 layer**, whatever the weight
functions. An operand that reads one input channel (at any pixels, with any coefficients) can serve only that
channel, and each channel needs `M · N` products of its own. -/
theorem gemm_channel_local
    (α : Fin R → Fin M × Fin K → ℚ) (b : Fin R → (Fin K × Fin N → ℚ) → ℚ)
    (lam : Fin M × Fin N → Fin R → ℚ)
    (hloc : ∀ k, ∃ c, ∀ p c', c' ≠ c → α k (p, c') = 0)
    (hex : ∀ (x : Fin M × Fin K → ℚ) (w : Fin K × Fin N → ℚ) (p : Fin M) (o : Fin N),
      ∑ k, lam (p, o) k * (α k ⬝ᵥ x) * b k w = ∑ c : Fin K, x (p, c) * w (c, o)) :
    K * (M * N) ≤ R := by
  let S : Fin K → Finset (Fin R) := fun c => univ.filter fun k => ∃ p, α k (p, c) ≠ 0
  have hS : ∀ c, M * N ≤ (S c).card := by
    intro c
    let L : Matrix (Fin M × Fin N) (S c) ℚ := Matrix.of fun j k => lam j k
    let G : Matrix (S c) (Fin M × Fin N) ℚ :=
      Matrix.of fun k j' => α k (j'.1, c) * b k (Pi.single (c, j'.2) 1)
    have hLG : L * G = 1 := by
      ext j j'
      have h := hex (Pi.single (j'.1, c) 1) (Pi.single (c, j'.2) 1) j.1 j.2
      simp only [dotProduct_single, mul_one, Prod.mk.eta] at h
      rw [unit_rhs2] at h
      rw [Matrix.mul_apply, Matrix.one_apply]
      simp only [L, G, Matrix.of_apply]
      rw [Finset.sum_coe_sort (S c) (fun k => lam j k * (α k (j'.1, c) * b k (Pi.single (c, j'.2) 1))),
        Finset.sum_filter_of_ne (fun k _ hk => ⟨j'.1, fun h0 => by simp [h0] at hk⟩), ← h]
      exact Finset.sum_congr rfl (fun x _ => by ring)
    have h1 := Matrix.rank_mul_le_right L G
    rw [hLG, Matrix.rank_one, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin] at h1
    exact h1.trans ((Matrix.rank_le_card_height G).trans (Fintype.card_coe (S c)).le)
  have hdisj : ((univ : Finset (Fin K)) : Set (Fin K)).PairwiseDisjoint S := by
    intro c _ c' _ hne
    rw [Function.onFun, Finset.disjoint_left]
    intro k hk hk'
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hk hk'
    obtain ⟨p, hp⟩ := hk
    obtain ⟨p', hp'⟩ := hk'
    obtain ⟨c0, h0⟩ := hloc k
    have e1 : c = c0 := by
      by_contra hc
      exact hp (h0 p c hc)
    have e2 : c' = c0 := by
      by_contra hc
      exact hp' (h0 p' c' hc)
    exact hne (e1.trans e2.symm)
  calc K * (M * N) = ∑ _c : Fin K, M * N := by simp
    _ ≤ ∑ c, (S c).card := Finset.sum_le_sum fun c _ => hS c
    _ = (univ.biUnion S).card := (Finset.card_biUnion hdisj).symm
    _ ≤ R := by simpa using Finset.card_le_univ (univ.biUnion S)

end Gemm
