import Mathlib
import Proofs.Wino

/-!
# Exact fast convolution on 8-bit multipliers: the wraparound class (round 17)

`Barrier.lean` proves that exact fast convolution with 8-bit *affine* operands cannot beat the direct
algorithm, and leaves wrapped operands outside its model. This file settles the wrapped case.

An 8-bit activation operand `c · x`, fed to `vpdpbusd` as `(c · x + 128) mod 256` with a sparse exact carry
correction (`Wino.lo`, `Wino.hi`), stays carry-free on codes inside a narrow window exactly when `c` is a single
code or has coefficient sum zero: a nonzero coefficient sum moves with the local level of the image, a zero sum
does not. Call these operands *wraparound-safe*.

**Lower bounds (any weight functions, over `ℚ`).**
* `wrap_lower`: `F(m, r)` with wraparound-safe operands needs `R ≥ m + r` products (`m, r ≥ 2`, `m + r ≥ 5`),
  one more than Winograd's unrestricted minimum `m + r - 1`; affine operands and activation-only or weight-only
  terms are allowed.
* `wrap_lower_2d`: `F(m × m, r × r)` needs `R ≥ (m + r - 1)² + 1`: 17 for `F(2×2, 3×3)`, against Winograd's 16
  and the deployed tensor algorithm's 25.
* `weight_support`: with any activation operands at all, linear weight operands have total support at least
  `m · r`; `weight_single_tap`: if every weight operand reads one tap (an int8 operand for every int8 weight
  must), then `R ≥ m · r` and the direct algorithm is optimal.

So every exact fast algorithm on 8×8-bit multipliers must wrap the activations *and* let weight operands
overflow int8 (handled offline, as the deployed carry-sparse Winograd does with `clamp8` plus residuals).

**Algorithms.**
* `f23_wrap`: the deployed 5-product `F(2,3)` meets `m + r`, so `wrap_lower` is tight in 1-D.
* `wrap_attains_2d`, `c17_class`: Winograd's `F(2×2, 3×3)` with its one non-zero-sum operand split into a
  single code plus a zero-sum rest: 17 wraparound-safe products, so `f2x2_3x3_wrap_min`: the minimum is exactly
  17. (Its weight operands `G w Gᵀ` are sums of up to 9 taps with factors `1/2`, `1/4`: far outside int8, which
  is what `weight_support` says a fast algorithm must pay.)
* `f43d`: a two-anchor `F(4,3)` with 8 products, operands raw codes or differences of two codes, output
  transform in `{-1, 0, 1}`, no division; `wino64d`, its tensor square, is a 64-product 4×4 block whose operands
  combine at most 4 codes (the earlier 64-product block `Wino.wino64` needs 16-code operands).

The proof of the lower bounds: with `R` at most the number of inputs the operands form a basis; the dual vectors
have product form `φ_l(j + t) = λ_jl b_l(e_t)`, so each row and column is a rank-one Hankel sequence
(`u_s u_{s+2} = u_{s+1}²`); a sequence of that kind with a zero vanishes at positions 1 and 2 (`hankel_vanish`).
Some operand is not zero-sum (else the all-ones input is annihilated), so it is a single code; all other dual
vectors vanish at its cell, hence at two fixed cells, and the identity `Σ_k φ_k(p) c_k(p) = 1` at those cells
forces the single-code operand to be nonzero at both.
-/

open Finset

namespace WrapClass

/-- Activation operands of the two-anchor `F(4,3)`: two raw codes and six differences of two codes. -/
def dt8d (d : ℕ → ℤ) : ℕ → ℤ
  | 0 => d 2
  | 1 => d 3
  | 2 => d 0 - d 2
  | 3 => d 1 - d 2
  | 4 => d 1 - d 3
  | 5 => d 2 - d 4
  | 6 => d 3 - d 4
  | _ => d 3 - d 5

/-- Weight operands (offline): `S = g₀ + g₁ + g₂` twice, then single taps and pair sums. -/
def gt8d (g : ℕ → ℤ) : ℕ → ℤ
  | 0 => g 0 + g 1 + g 2
  | 1 => g 0 + g 1 + g 2
  | 2 => g 0
  | 3 => g 1
  | 4 => g 0 + g 1
  | 5 => g 1 + g 2
  | 6 => g 1
  | _ => g 2

/-- Output transform, entries in `{-1, 0, 1}`. -/
def at8d : ℕ → ℕ → ℤ
  | 0, 0 => 1
  | 0, 2 => 1
  | 0, 3 => 1
  | 1, 1 => 1
  | 1, 3 => -1
  | 1, 4 => 1
  | 2, 0 => 1
  | 2, 5 => -1
  | 2, 6 => 1
  | 3, 1 => 1
  | 3, 6 => -1
  | 3, 7 => -1
  | _, _ => 0

/-- **Two-anchor `F(4,3)`**: 8 products compute the 4 outputs of a 3-tap correlation exactly. -/
theorem f43d (d g : ℕ → ℤ) (i : ℕ) (hi4 : i < 4) :
    ∑ k ∈ range 8, at8d i k * (dt8d d k * gt8d g k) = ∑ r ∈ range 3, g r * d (i + r) := by
  interval_cases i <;> simp [at8d, dt8d, gt8d, Finset.sum_range_succ] <;> ring

/-- Every activation operand is a raw code or a difference of two codes. -/
theorem dt8d_class (d : ℕ → ℤ) (k : ℕ) :
    (∃ a, dt8d d k = d a) ∨ ∃ a b, dt8d d k = d a - d b := by
  rcases k with _ | _ | _ | _ | _ | _ | _ | k
  · exact Or.inl ⟨2, rfl⟩
  · exact Or.inl ⟨3, rfl⟩
  · exact Or.inr ⟨0, 2, rfl⟩
  · exact Or.inr ⟨1, 2, rfl⟩
  · exact Or.inr ⟨1, 3, rfl⟩
  · exact Or.inr ⟨2, 4, rfl⟩
  · exact Or.inr ⟨3, 4, rfl⟩
  · exact Or.inr ⟨3, 5, rfl⟩

/-- **The 64-product 4×4 block with operands of at most 4 codes**, by `Wino.tensor_exact`. -/
theorem wino64d (x g : ℕ → ℕ → ℤ) (i j : ℕ) (hi4 : i < 4) (hj4 : j < 4) :
    ∑ α ∈ range 8, ∑ β ∈ range 8, at8d i α * at8d j β *
        (dt8d (fun a => dt8d (x a) β) α * gt8d (fun r => gt8d (g r) β) α)
      = ∑ r ∈ range 3, ∑ s ∈ range 3, g r s * x (i + r) (j + s) :=
  Wino.tensor_exact 8 4 3 dt8d gt8d at8d (fun d g i hi4 => f43d d g i hi4) x g i j hi4 hj4

/-! ## Tightness in 1-D: the deployed 5-product `F(2,3)` -/

/-- Operands of the deployed `F(2,3)` (the 1-D factor of the 25-product 2×2 tile): `x₀ - x₁`, `x₁`,
`x₂ - x₁`, `x₂`, `x₃`. -/
def dt5 (d : ℕ → ℤ) : ℕ → ℤ
  | 0 => d 0 - d 1
  | 1 => d 1
  | 2 => d 2 - d 1
  | 3 => d 2
  | _ => d 3

def gt5 (g : ℕ → ℤ) : ℕ → ℤ
  | 0 => g 0
  | 1 => g 0 + g 1
  | 2 => g 1
  | _ => g 2

def at5 : ℕ → ℕ → ℤ
  | 0, 0 => 1
  | 0, 1 => 1
  | 0, 3 => 1
  | 1, 1 => 1
  | 1, 2 => 1
  | 1, 4 => 1
  | _, _ => 0

/-- `m + r = 5` products for `F(2,3)` with single-code or difference operands: `wrap_lower` is tight. -/
theorem f23_wrap (d g : ℕ → ℤ) (i : ℕ) (hi : i < 2) :
    ∑ k ∈ range 5, at5 i k * (dt5 d k * gt5 g k) = ∑ r ∈ range 3, g r * d (i + r) := by
  interval_cases i <;> simp [at5, dt5, gt5, Finset.sum_range_succ] <;> ring

theorem dt5_class (d : ℕ → ℤ) (k : ℕ) :
    (∃ a, dt5 d k = d a) ∨ ∃ a b, dt5 d k = d a - d b := by
  rcases k with _ | _ | _ | _ | k
  · exact Or.inr ⟨0, 1, rfl⟩
  · exact Or.inl ⟨1, rfl⟩
  · exact Or.inr ⟨2, 1, rfl⟩
  · exact Or.inl ⟨2, rfl⟩
  · exact Or.inl ⟨3, rfl⟩

/-! ## Tightness in 2-D: 17 products for `F(2×2, 3×3)` -/

/-- Winograd's `F(2,3)` (Lavin–Gray): input transform `Bᵀ`, weight transform `G`, output transform `Aᵀ`. -/
def BT : Fin 4 → Fin 4 → ℚ := ![![1, 0, -1, 0], ![0, 1, 1, 0], ![0, -1, 1, 0], ![0, 1, 0, -1]]
def GM : Fin 4 → Fin 3 → ℚ := ![![1, 0, 0], ![1/2, 1/2, 1/2], ![1/2, -1/2, 1/2], ![0, 0, 1]]
def AT : Fin 2 → Fin 4 → ℚ := ![![1, 1, 1, 0], ![0, 1, -1, -1]]

/-- The 17 operands: Winograd's 16 tensor operands `Bᵀ x B`, of which only `(1,1)` has a nonzero coefficient
sum (`x₁₁ + x₁₂ + x₂₁ + x₂₂`); it is split into the single code `4 x₁₁` and the zero-sum rest
`x₁₂ + x₂₁ + x₂₂ - 3 x₁₁` (the `none` product). -/
def c17 : Option (Fin 4 × Fin 4) → Fin 4 × Fin 4 → ℚ
  | none => fun p => if p = (1, 2) ∨ p = (2, 1) ∨ p = (2, 2) then 1 else if p = (1, 1) then -3 else 0
  | some q => if q = (1, 1) then (4 : ℚ) • Pi.single (1, 1) 1 else fun p => BT q.1 p.1 * BT q.2 p.2

/-- Weight operands `G w Gᵀ` (rational, computed offline); the split product reuses the `(1,1)` weight. -/
def b17 : Option (Fin 4 × Fin 4) → (Fin 3 × Fin 3 → ℚ) → ℚ
  | none, w => ∑ t : Fin 3 × Fin 3, GM 1 t.1 * GM 1 t.2 * w t
  | some q, w => ∑ t : Fin 3 × Fin 3, GM q.1 t.1 * GM q.2 t.2 * w t

def l17 : Fin 2 × Fin 2 → Option (Fin 4 × Fin 4) → ℚ
  | j, none => AT j.1 1 * AT j.2 1
  | j, some q => AT j.1 q.1 * AT j.2 q.2

/-- The 17-product algorithm is exact. -/
theorem wrap_attains_2d (x : Fin 4 × Fin 4 → ℚ) (w : Fin 3 × Fin 3 → ℚ) (j : Fin 2 × Fin 2) :
    ∑ k, l17 j k * (c17 k ⬝ᵥ x) * b17 k w =
      ∑ t : Fin 3 × Fin 3, w t * x (⟨j.1 + t.1, by omega⟩, ⟨j.2 + t.2, by omega⟩) := by
  obtain ⟨j1, j2⟩ := j
  fin_cases j1 <;> fin_cases j2 <;>
    simp [Fintype.sum_option, Fintype.sum_prod_type, Fin.sum_univ_four, Fin.sum_univ_three, c17, b17, l17,
      BT, GM, AT, dotProduct, Pi.single_apply] <;> ring

/-- Every one of the 17 operands is a single code or zero-sum. -/
theorem c17_class (k : Option (Fin 4 × Fin 4)) :
    (∃ (i : Fin 4 × Fin 4) (a : ℚ), c17 k = a • Pi.single i (1 : ℚ)) ∨ ∑ i, c17 k i = 0 := by
  rcases k with _ | ⟨q1, q2⟩
  · right
    simp [c17, Fintype.sum_prod_type, Fin.sum_univ_four]
    norm_num
  · by_cases hq : (q1, q2) = ((1 : Fin 4), (1 : Fin 4))
    · left
      exact ⟨(1, 1), 4, by simp [c17, hq]⟩
    · right
      have hq' : ¬ (q1 = 1 ∧ q2 = 1) := fun h => hq (by rw [h.1, h.2])
      simp only [c17, hq, if_false, Fintype.sum_prod_type]
      fin_cases q1 <;> fin_cases q2 <;> simp_all [Fin.sum_univ_four, BT]

/-! ## The lower bound: wraparound-safe operands cost one product over Winograd's minimum -/

/-- A sequence satisfying the rank-one Hankel relations `u s * u (s+2) = u (s+1)^2` on `[0, n)` that vanishes at
some position vanishes at positions 1 and 2 (`n ≥ 4`). (Such a sequence is geometric or supported on the last
position; a geometric sequence with a nonzero ratio vanishes nowhere.) -/
theorem hankel_vanish (u : ℕ → ℚ) (n : ℕ) (hn : 4 ≤ n)
    (hrel : ∀ s, s + 2 < n → u s * u (s + 2) = u (s + 1) ^ 2) (i : ℕ) (hi : i < n) (h0 : u i = 0) :
    u 1 = 0 ∧ u 2 = 0 := by
  by_cases hu0 : u 0 = 0
  · have h1 : u 1 = 0 := by
      have h := hrel 0 (by omega)
      rw [hu0, zero_mul] at h
      exact pow_eq_zero_iff (two_ne_zero) |>.mp h.symm
    have h2 : u 2 = 0 := by
      have h := hrel 1 (by omega)
      rw [h1, zero_mul] at h
      exact pow_eq_zero_iff (two_ne_zero) |>.mp h.symm
    exact ⟨h1, h2⟩
  · have h1 : u 1 = 0 := by
      by_contra hu1
      have hall : ∀ s, s + 1 < n → u s ≠ 0 ∧ u (s + 1) ≠ 0 := by
        intro s
        induction s with
        | zero => intro _; exact ⟨hu0, hu1⟩
        | succ s ih =>
          intro hs
          obtain ⟨hs0, hs1⟩ := ih (by omega)
          refine ⟨hs1, fun h2 => ?_⟩
          have h := hrel s (by omega)
          rw [h2, mul_zero] at h
          exact hs1 (pow_eq_zero_iff (two_ne_zero) |>.mp h.symm)
      rcases i with _ | i
      · exact hu0 h0
      · exact (hall i (by omega)).2 h0
    have h2 : u 2 = 0 := by
      have h := hrel 0 (by omega)
      rw [h1] at h
      simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_eq_zero, hu0, false_or] at h
      exact h
    exact ⟨h1, h2⟩

/-- Every index `s < n` splits as `j + t` with `j < m`, `t < r` (`n + 1 = m + r`). -/
lemma split_idx {m r n : ℕ} (hm : 1 ≤ m) (hr : 1 ≤ r) (hn : n + 1 = m + r) (s : ℕ) (hs : s < n) :
    ∃ j t, j < m ∧ t < r ∧ j + t = s := by
  by_cases h : s < m
  · exact ⟨s, 0, h, by omega, by omega⟩
  · exact ⟨m - 1, s - (m - 1), by omega, by omega, by omega⟩

/-- Every index `s` with `s + 2 < n` splits as `j + t` with `j + 1 < m`, `t + 1 < r`. -/
lemma split_idx2 {m r n : ℕ} (hm : 2 ≤ m) (hr : 2 ≤ r) (hn : n + 1 = m + r) (s : ℕ)
    (hs : s + 2 < n) : ∃ j t, j + 1 < m ∧ t + 1 < r ∧ j + t = s := by
  by_cases h : s + 1 < m
  · exact ⟨s, 0, h, by omega, by omega⟩
  · exact ⟨m - 2, s - (m - 2), by omega, by omega, by omega⟩

/-- **Wraparound-safe operands cost one product over Winograd's minimum.**

`F(m, r)` (`m` outputs of an `r`-tap correlation over `n = m + r - 1` inputs) computed exactly as
`y_j = Σ_k λ_jk (c_k · x) b_k(w)`, with any weight functions `b_k`, needs `R ≥ m + r` products when every
activation operand `c_k` is a multiple of a single code or has coefficient sum zero (the operands that pass
through an 8-bit wrap without carries in any window), for `m, r ≥ 2` and `n ≥ 4`. Unrestricted, Winograd's
minimum is `m + r - 1`.

Proof: with `R ≤ n` the operand matrix is invertible; the columns `φ_l` of its inverse are dual to the
operands, so `φ_l(j + t) = λ_jl b_l(e_t)` is a rank-one Hankel sequence. Some operand is not zero-sum (else the
all-ones vector is annihilated), so it is a single code `a e_{i₀}`; every other dual vector vanishes at `i₀`,
hence at positions 1 and 2 (`hankel_vanish`); then the identity `Σ_k φ_k(p) c_k(p) = 1` at `p = 1` and `p = 2`
forces that single operand to be nonzero at both positions. -/
theorem wrap_lower_core {m r n R : ℕ} (hm : 2 ≤ m) (hr : 2 ≤ r) (hn : n + 1 = m + r) (h4 : 4 ≤ n)
    (c : Fin R → Fin n → ℚ) (b : Fin R → (Fin r → ℚ) → ℚ) (lam : Fin m → Fin R → ℚ)
    (hc : ∀ k, (∃ (i : Fin n) (a : ℚ), c k = a • Pi.single i (1 : ℚ)) ∨ ∑ i, c k i = 0)
    (hex : ∀ (x : Fin n → ℚ) (w : Fin r → ℚ) (j : Fin m),
      ∑ k, lam j k * (c k ⬝ᵥ x) * b k w = ∑ t : Fin r, w t * x ⟨j + t, by omega⟩) :
    m + r ≤ R := by
  -- the algorithm evaluated at a unit weight vector reads one input
  have hunit : ∀ (x : Fin n → ℚ) (j : Fin m) (t : Fin r),
      ∑ k, lam j k * (c k ⬝ᵥ x) * b k (Pi.single t 1) = x ⟨j + t, by omega⟩ := by
    intro x j t
    rw [hex x (Pi.single t 1) j]
    simp [Pi.single_apply]
  -- the operands separate inputs
  have hinj : ∀ x : Fin n → ℚ, (∀ k, c k ⬝ᵥ x = 0) → x = 0 := by
    intro x hx
    funext s
    obtain ⟨j, t, hj, ht, hjt⟩ := split_idx (by omega) (by omega) hn s.1 s.2
    have h := hunit x ⟨j, hj⟩ ⟨t, ht⟩
    simp only [hx, mul_zero, zero_mul, Finset.sum_const_zero] at h
    have hs : s = ⟨j + t, by omega⟩ := Fin.ext (by simp [hjt])
    rw [hs, Pi.zero_apply]
    exact h.symm
  have hlin : Function.Injective (Matrix.of c).mulVecLin := by
    intro x y hxy
    have h := hinj (x - y) (fun k => by
      have := congrFun hxy k
      simp only [Matrix.mulVecLin_apply, Matrix.mulVec, Matrix.of_apply] at this
      rw [dotProduct_sub, sub_eq_zero]
      exact this)
    exact sub_eq_zero.mp h
  have hnR : n ≤ R := by
    have := LinearMap.finrank_le_finrank_of_injective hlin
    simpa using this
  by_contra hlt
  push_neg at hlt
  have hRn : R = n := by omega
  subst hRn
  -- the operand matrix is invertible
  have hU : IsUnit (Matrix.of c) := Matrix.mulVec_injective_iff_isUnit.mp hlin
  have hdet : IsUnit (Matrix.of c).det := (Matrix.isUnit_iff_isUnit_det _).mp hU
  have h1 := Matrix.mul_nonsing_inv (Matrix.of c) hdet
  have h2 := Matrix.nonsing_inv_mul (Matrix.of c) hdet
  set N := (Matrix.of c)⁻¹ with hN
  have hdual : ∀ k l, c k ⬝ᵥ (fun i => N i l) = if k = l then 1 else 0 := by
    intro k l
    have := congrFun (congrFun h1 k) l
    rw [Matrix.mul_apply, Matrix.one_apply] at this
    simpa [dotProduct] using this
  have hrecon : ∀ p q, ∑ k, N p k * c k q = if p = q then 1 else 0 := by
    intro p q
    have := congrFun (congrFun h2 p) q
    rw [Matrix.mul_apply, Matrix.one_apply] at this
    simpa using this
  -- dual vectors have product form, hence satisfy the rank-one Hankel relations
  have hprod : ∀ l (a : ℕ) (ha : a < R) (j : Fin m) (t : Fin r), (j : ℕ) + t = a →
      N ⟨a, ha⟩ l = lam j l * b l (Pi.single t 1) := by
    intro l a ha j t hjt
    have h := hunit (fun i => N i l) j t
    rw [Finset.sum_eq_single l (fun k _ hkl => by simp [hdual, hkl]) (by simp)] at h
    rw [hdual, if_pos rfl, mul_one] at h
    have ha' : (⟨a, ha⟩ : Fin R) = ⟨j + t, by omega⟩ := Fin.ext (by simp [hjt])
    rw [ha', ← h]
  set u : Fin R → ℕ → ℚ := fun l s => if h : s < R then N ⟨s, h⟩ l else 0 with hu
  have hrel : ∀ l s, s + 2 < R → u l s * u l (s + 2) = u l (s + 1) ^ 2 := by
    intro l s hs
    obtain ⟨j, t, hj, ht, hjt⟩ := split_idx2 hm hr hn s hs
    have e0 := hprod l s (by omega) ⟨j, by omega⟩ ⟨t, by omega⟩ (by simp [hjt])
    have e2 := hprod l (s + 2) (by omega) ⟨j + 1, hj⟩ ⟨t + 1, ht⟩ (by simp; omega)
    have e1 := hprod l (s + 1) (by omega) ⟨j + 1, hj⟩ ⟨t, by omega⟩ (by simp; omega)
    have e1' := hprod l (s + 1) (by omega) ⟨j, by omega⟩ ⟨t + 1, ht⟩ (by simp; omega)
    simp only [hu, dif_pos (show s < R by omega), dif_pos (show s + 1 < R by omega),
      dif_pos hs]
    rw [e0, e2, sq]
    nth_rewrite 1 [e1]
    rw [e1']
    ring
  -- some operand is not zero-sum, so it is a single code
  obtain ⟨k0, hk0⟩ : ∃ k0, ∑ i, c k0 i ≠ 0 := by
    by_contra hall
    push_neg at hall
    have h := congrFun (hinj (fun _ => 1) (fun k => by simp [dotProduct, hall k])) ⟨0, by omega⟩
    simp at h
  obtain ⟨i0, a, ha⟩ : ∃ (i : Fin R) (a : ℚ), c k0 = a • Pi.single i (1 : ℚ) := by
    rcases hc k0 with h | h
    · exact h
    · exact absurd h hk0
  have ha0 : a ≠ 0 := by
    rintro rfl
    apply hk0
    simp [ha]
  -- every other dual vector vanishes at `i₀`, hence at positions 1 and 2
  have hvan : ∀ l, l ≠ k0 → ∀ p : Fin R, (p : ℕ) = 1 ∨ (p : ℕ) = 2 → N p l = 0 := by
    intro l hl p hp
    have hz : N i0 l = 0 := by
      have := hdual k0 l
      rw [if_neg (Ne.symm hl), ha, smul_dotProduct, single_dotProduct] at this
      simpa [ha0] using this
    have hv := hankel_vanish (u l) R h4 (hrel l) i0 i0.2 (by simp [hu, hz])
    rcases hp with hp | hp
    · have := hv.1
      simp only [hu, dif_pos (show 1 < R by omega)] at this
      rw [show p = ⟨1, by omega⟩ from Fin.ext hp]
      exact this
    · have := hv.2
      simp only [hu, dif_pos (show 2 < R by omega)] at this
      rw [show p = ⟨2, by omega⟩ from Fin.ext hp]
      exact this
  -- the reconstruction identity at positions 1 and 2 forces two nonzero entries in `c k0`
  have key : ∀ p : Fin R, (p : ℕ) = 1 ∨ (p : ℕ) = 2 → p = i0 := by
    intro p hp
    have hr := hrecon p p
    rw [if_pos rfl, Finset.sum_eq_single k0 (fun k _ hk => by rw [hvan k hk p hp, zero_mul])
      (by simp)] at hr
    by_contra hne
    rw [ha] at hr
    simp [Pi.single_apply, hne] at hr
  have e1 := key ⟨1, by omega⟩ (Or.inl rfl)
  have e2 := key ⟨2, by omega⟩ (Or.inr rfl)
  have := e1.trans e2.symm
  simp [Fin.ext_iff] at this

/-- The same bound when operands may be affine and the algorithm may add terms in the activations alone
and in the weights alone (`p`, `q`): such terms cost no activation-by-weight product, and an operand offset
`(c · x + d) b(w)` only adds the weight-only term `d b(w)`. So the engine's `+128` window shift and its
`-128 g` correction are covered. -/
theorem wrap_lower {m r n R : ℕ} (hm : 2 ≤ m) (hr : 2 ≤ r) (hn : n + 1 = m + r) (h4 : 4 ≤ n)
    (c : Fin R → Fin n → ℚ) (b : Fin R → (Fin r → ℚ) → ℚ) (lam : Fin m → Fin R → ℚ)
    (p : Fin m → (Fin n → ℚ) → ℚ) (q : Fin m → (Fin r → ℚ) → ℚ)
    (hc : ∀ k, (∃ (i : Fin n) (a : ℚ), c k = a • Pi.single i (1 : ℚ)) ∨ ∑ i, c k i = 0)
    (hex : ∀ (x : Fin n → ℚ) (w : Fin r → ℚ) (j : Fin m),
      ∑ k, lam j k * (c k ⬝ᵥ x) * b k w + p j x + q j w
        = ∑ t : Fin r, w t * x ⟨j + t, by omega⟩) :
    m + r ≤ R := by
  refine wrap_lower_core hm hr hn h4 c (fun k w => b k w - b k 0) lam hc (fun x w j => ?_)
  have h1 := hex x w j
  have h2 := hex x 0 j
  have h3 := hex 0 w j
  have h0 := hex 0 0 j
  simp only [Pi.zero_apply, zero_mul, mul_zero, Finset.sum_const_zero, dotProduct_zero,
    zero_add] at h2 h3 h0
  simp only [mul_sub, Finset.sum_sub_distrib]
  linarith

/-! ## The weight side: a support budget -/

/-- **Weight-side support budget.** In any exact algorithm `y_j = Σ_k λ_jk a_k(x) (β_k · w)` for `F(m, r)`,
with *any* activation functions `a_k` (wrapped, carried, nonlinear) and linear weight operands `β_k`, each tap
appears in at least `m` weight operands, so the operands' total support is at least `m · r`, the direct
algorithm's multiplication count. -/
theorem weight_support {m r n R : ℕ} (hn : n + 1 = m + r)
    (a : Fin R → (Fin n → ℚ) → ℚ) (β : Fin R → Fin r → ℚ) (lam : Fin m → Fin R → ℚ)
    (hex : ∀ (x : Fin n → ℚ) (w : Fin r → ℚ) (j : Fin m),
      ∑ k, lam j k * a k x * (β k ⬝ᵥ w) = ∑ t : Fin r, w t * x ⟨j + t, by omega⟩) :
    m * r ≤ ∑ k, (univ.filter fun t => β k t ≠ 0).card := by
  have htap : ∀ t : Fin r, m ≤ (univ.filter fun k => β k t ≠ 0).card := by
    intro t
    let S := univ.filter fun k => β k t ≠ 0
    let L : Matrix (Fin m) S ℚ := Matrix.of fun j k => lam j k * β k t
    let A : Matrix S (Fin m) ℚ := Matrix.of fun k j' => a k (Pi.single ⟨j' + t, by omega⟩ 1)
    have hLA : L * A = 1 := by
      ext j j'
      have h := hex (Pi.single ⟨j' + t, by omega⟩ 1) (Pi.single t 1) j
      simp only [dotProduct_single, mul_one] at h
      rw [Fintype.sum_eq_single t (fun t' ht' => by simp [Pi.single_apply, ht'])] at h
      simp only [Pi.single_apply, Fin.mk.injEq, add_left_inj, ite_true, one_mul, Fin.val_inj] at h
      rw [Matrix.mul_apply, Matrix.one_apply]
      simp only [L, A, Matrix.of_apply]
      rw [Finset.sum_coe_sort S (fun k => lam j k * β k t * a k (Pi.single ⟨j' + t, by omega⟩ 1)),
        Finset.sum_filter_of_ne (fun k _ hk => by intro h0; simp [h0] at hk), ← h]
      exact Finset.sum_congr rfl (fun x _ => by ring)
    have h1 := Matrix.rank_mul_le_right L A
    rw [hLA, Matrix.rank_one, Fintype.card_fin] at h1
    exact h1.trans ((Matrix.rank_le_card_height A).trans (Fintype.card_coe S).le)
  calc m * r = ∑ _t : Fin r, m := by simp [mul_comm]
    _ ≤ ∑ t : Fin r, (univ.filter fun k => β k t ≠ 0).card := Finset.sum_le_sum fun t _ => htap t
    _ = ∑ k, (univ.filter fun t => β k t ≠ 0).card := by
        simp only [Finset.card_filter]
        exact Finset.sum_comm

/-- **Both sides 8-bit: direct is optimal.** If every weight operand reads one tap (as an int8 operand must,
for every int8 weight, by `Barrier.operand_l1` on the weight side), then `R ≥ m · r`, whatever the
activation operands do. -/
theorem weight_single_tap {m r n R : ℕ} (hn : n + 1 = m + r)
    (a : Fin R → (Fin n → ℚ) → ℚ) (β : Fin R → Fin r → ℚ) (lam : Fin m → Fin R → ℚ)
    (hβ : ∀ k, (univ.filter fun t => β k t ≠ 0).card ≤ 1)
    (hex : ∀ (x : Fin n → ℚ) (w : Fin r → ℚ) (j : Fin m),
      ∑ k, lam j k * a k x * (β k ⬝ᵥ w) = ∑ t : Fin r, w t * x ⟨j + t, by omega⟩) :
    m * r ≤ R := by
  have := weight_support hn a β lam hex
  calc m * r ≤ ∑ k, (univ.filter fun t => β k t ≠ 0).card := this
    _ ≤ ∑ _k : Fin R, 1 := Finset.sum_le_sum fun k _ => hβ k
    _ = R := by simp

/-- `vanish` on `Fin n`: a rank-one Hankel sequence with a zero vanishes at positions 1 and 2. -/
lemma hankel_vanish_fin {n : ℕ} (h4 : 4 ≤ n) (u : Fin n → ℚ)
    (hrel : ∀ s (hs : s + 2 < n), u ⟨s, by omega⟩ * u ⟨s + 2, hs⟩ = u ⟨s + 1, by omega⟩ ^ 2)
    (i : Fin n) (h0 : u i = 0) : u ⟨1, by omega⟩ = 0 ∧ u ⟨2, by omega⟩ = 0 := by
  have h := hankel_vanish (fun s => if h : s < n then u ⟨s, h⟩ else 0) n h4
    (fun s hs => by
      simp only [dif_pos (show s < n by omega), dif_pos (show s + 1 < n by omega), dif_pos hs]
      exact hrel s hs) i i.2 (by simp [h0])
  simpa [dif_pos (show 1 < n by omega), dif_pos (show 2 < n by omega)] using h

/-- Operands that separate the inputs, and are no more numerous than the inputs, have a dual family:
`c_k · φ_l = δ_kl` and `Σ_k φ_k(p) c_k(q) = δ_pq`. -/
lemma dual_family {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq ι] [DecidableEq κ]
    (c : κ → ι → ℚ) (hinj : ∀ x : ι → ℚ, (∀ k, c k ⬝ᵥ x = 0) → x = 0)
    (hcard : Fintype.card κ ≤ Fintype.card ι) :
    ∃ φ : κ → ι → ℚ, (∀ k l, c k ⬝ᵥ φ l = if k = l then 1 else 0) ∧
      (∀ p q, ∑ k, φ k p * c k q = if p = q then 1 else 0) := by
  have hlin : Function.Injective (Matrix.of c).mulVecLin := by
    intro x y hxy
    have h := hinj (x - y) (fun k => by
      have := congrFun hxy k
      simp only [Matrix.mulVecLin_apply, Matrix.mulVec, Matrix.of_apply] at this
      rw [dotProduct_sub, sub_eq_zero]
      exact this)
    exact sub_eq_zero.mp h
  have hle : Fintype.card ι ≤ Fintype.card κ := by
    have := LinearMap.finrank_le_finrank_of_injective hlin
    simpa using this
  let e : κ ≃ ι := Fintype.equivOfCardEq (le_antisymm hcard hle)
  let A : Matrix ι ι ℚ := Matrix.of fun p q => c (e.symm p) q
  have hAinj : Function.Injective A.mulVec := by
    intro x y hxy
    apply hlin
    funext k
    have := congrFun hxy (e k)
    simpa [A, Matrix.mulVec, Matrix.mulVecLin_apply] using this
  have hU : IsUnit A := Matrix.mulVec_injective_iff_isUnit.mp hAinj
  have hdet : IsUnit A.det := (Matrix.isUnit_iff_isUnit_det _).mp hU
  have h1 := Matrix.mul_nonsing_inv A hdet
  have h2 := Matrix.nonsing_inv_mul A hdet
  refine ⟨fun l i => A⁻¹ i (e l), fun k l => ?_, fun p q => ?_⟩
  · have := congrFun (congrFun h1 (e k)) (e l)
    rw [Matrix.mul_apply, Matrix.one_apply] at this
    simpa [A, dotProduct, e.injective.eq_iff] using this
  · have := congrFun (congrFun h2 p) q
    rw [Matrix.mul_apply, Matrix.one_apply] at this
    rw [← this]
    exact Fintype.sum_equiv e _ _ (fun k => by simp [A])

/-- **2-D: wraparound-safe operands cost one product over Winograd's minimum `(m + r - 1)²`.**
For `F(m × m, r × r)` with `m, r ≥ 2`, `n = m + r - 1 ≥ 4`: at least `n² + 1` products (17 for `F(2×2, 3×3)`,
against Winograd's 16 and the deployed tensor algorithm's 25). A dual vector that vanishes at the single-code
operand's cell vanishes, through its column, at row 1, and then along row 1 at columns 1 and 2. -/
theorem wrap_lower_2d {m r n : ℕ} {κ : Type*} [Fintype κ] [DecidableEq κ]
    (hm : 2 ≤ m) (hr : 2 ≤ r) (hn : n + 1 = m + r) (h4 : 4 ≤ n)
    (c : κ → Fin n × Fin n → ℚ) (b : κ → (Fin r × Fin r → ℚ) → ℚ) (lam : Fin m × Fin m → κ → ℚ)
    (hc : ∀ k, (∃ (i : Fin n × Fin n) (a : ℚ), c k = a • Pi.single i (1 : ℚ)) ∨ ∑ i, c k i = 0)
    (hex : ∀ (x : Fin n × Fin n → ℚ) (w : Fin r × Fin r → ℚ) (j : Fin m × Fin m),
      ∑ k, lam j k * (c k ⬝ᵥ x) * b k w =
        ∑ t : Fin r × Fin r, w t * x (⟨j.1 + t.1, by omega⟩, ⟨j.2 + t.2, by omega⟩)) :
    n * n + 1 ≤ Fintype.card κ := by
  have hunit : ∀ (x : Fin n × Fin n → ℚ) (j : Fin m × Fin m) (t : Fin r × Fin r),
      ∑ k, lam j k * (c k ⬝ᵥ x) * b k (Pi.single t 1) =
        x (⟨j.1 + t.1, by omega⟩, ⟨j.2 + t.2, by omega⟩) := by
    intro x j t
    rw [hex x (Pi.single t 1) j]
    simp [Pi.single_apply]
  have hinj : ∀ x : Fin n × Fin n → ℚ, (∀ k, c k ⬝ᵥ x = 0) → x = 0 := by
    intro x hx
    funext p
    obtain ⟨j1, t1, hj1, ht1, h1⟩ := split_idx (by omega) (by omega) hn p.1.1 p.1.2
    obtain ⟨j2, t2, hj2, ht2, h2⟩ := split_idx (by omega) (by omega) hn p.2.1 p.2.2
    have h := hunit x (⟨j1, hj1⟩, ⟨j2, hj2⟩) (⟨t1, ht1⟩, ⟨t2, ht2⟩)
    simp only [hx, mul_zero, zero_mul, Finset.sum_const_zero] at h
    have hp : p = (⟨j1 + t1, by omega⟩, ⟨j2 + t2, by omega⟩) :=
      Prod.ext (Fin.ext (by simp [h1])) (Fin.ext (by simp [h2]))
    rw [hp, Pi.zero_apply]
    exact h.symm
  by_contra hlt
  push_neg at hlt
  obtain ⟨φ, hdual, hrecon⟩ := dual_family c hinj (by simp; omega)
  -- dual vectors have product form
  have hprod : ∀ l (pt : Fin n × Fin n) (j : Fin m × Fin m) (t : Fin r × Fin r),
      (j.1 : ℕ) + t.1 = pt.1 → (j.2 : ℕ) + t.2 = pt.2 →
      φ l pt = lam j l * b l (Pi.single t 1) := by
    intro l pt j t h1 h2
    have h := hunit (φ l) j t
    rw [Finset.sum_eq_single l (fun k _ hkl => by simp [hdual, hkl]) (by simp)] at h
    rw [hdual, if_pos rfl, mul_one] at h
    have hp : pt = (⟨j.1 + t.1, by omega⟩, ⟨j.2 + t.2, by omega⟩) :=
      Prod.ext (Fin.ext (by simp [h1])) (Fin.ext (by simp [h2]))
    rw [hp, ← h]
  -- so every column and every row is a rank-one Hankel sequence
  have hcol : ∀ l (a2 : Fin n) s (hs : s + 2 < n),
      φ l (⟨s, by omega⟩, a2) * φ l (⟨s + 2, hs⟩, a2) = φ l (⟨s + 1, by omega⟩, a2) ^ 2 := by
    intro l a2 s hs
    obtain ⟨j1, t1, hj1, ht1, h1⟩ := split_idx2 hm hr hn s hs
    obtain ⟨j2, t2, hj2, ht2, h2⟩ := split_idx (by omega) (by omega) hn a2.1 a2.2
    rw [hprod l _ (⟨j1, by omega⟩, ⟨j2, hj2⟩) (⟨t1, by omega⟩, ⟨t2, ht2⟩) (by simp [h1]) (by simp [h2]),
      hprod l _ (⟨j1 + 1, hj1⟩, ⟨j2, hj2⟩) (⟨t1 + 1, ht1⟩, ⟨t2, ht2⟩) (by simp; omega) (by simp [h2]),
      sq]
    nth_rewrite 1 [hprod l _ (⟨j1 + 1, hj1⟩, ⟨j2, hj2⟩) (⟨t1, by omega⟩, ⟨t2, ht2⟩) (by simp; omega)
      (by simp [h2])]
    rw [hprod l _ (⟨j1, by omega⟩, ⟨j2, hj2⟩) (⟨t1 + 1, ht1⟩, ⟨t2, ht2⟩) (by simp; omega) (by simp [h2])]
    ring
  have hrow : ∀ l (a1 : Fin n) s (hs : s + 2 < n),
      φ l (a1, ⟨s, by omega⟩) * φ l (a1, ⟨s + 2, hs⟩) = φ l (a1, ⟨s + 1, by omega⟩) ^ 2 := by
    intro l a1 s hs
    obtain ⟨j2, t2, hj2, ht2, h2⟩ := split_idx2 hm hr hn s hs
    obtain ⟨j1, t1, hj1, ht1, h1⟩ := split_idx (by omega) (by omega) hn a1.1 a1.2
    rw [hprod l _ (⟨j1, hj1⟩, ⟨j2, by omega⟩) (⟨t1, ht1⟩, ⟨t2, by omega⟩) (by simp [h1]) (by simp [h2]),
      hprod l _ (⟨j1, hj1⟩, ⟨j2 + 1, hj2⟩) (⟨t1, ht1⟩, ⟨t2 + 1, ht2⟩) (by simp [h1]) (by simp; omega),
      sq]
    nth_rewrite 1 [hprod l _ (⟨j1, hj1⟩, ⟨j2 + 1, hj2⟩) (⟨t1, ht1⟩, ⟨t2, by omega⟩) (by simp [h1])
      (by simp; omega)]
    rw [hprod l _ (⟨j1, hj1⟩, ⟨j2, by omega⟩) (⟨t1, ht1⟩, ⟨t2 + 1, ht2⟩) (by simp [h1]) (by simp; omega)]
    ring
  -- some operand is not zero-sum, so it is a single code
  obtain ⟨k0, hk0⟩ : ∃ k0, ∑ i, c k0 i ≠ 0 := by
    by_contra hall
    push_neg at hall
    have h := congrFun (hinj (fun _ => 1) (fun k => by simp [dotProduct, hall k]))
      (⟨0, by omega⟩, ⟨0, by omega⟩)
    simp at h
  obtain ⟨p0, a, ha⟩ : ∃ (i : Fin n × Fin n) (a : ℚ), c k0 = a • Pi.single i (1 : ℚ) := by
    rcases hc k0 with h | h
    · exact h
    · exact absurd h hk0
  have ha0 : a ≠ 0 := by
    rintro rfl
    apply hk0
    simp [ha]
  -- every other dual vector vanishes at cells (1, 1) and (1, 2)
  have hvan : ∀ l, l ≠ k0 → φ l (⟨1, by omega⟩, ⟨1, by omega⟩) = 0 ∧
      φ l (⟨1, by omega⟩, ⟨2, by omega⟩) = 0 := by
    intro l hl
    have hz : φ l p0 = 0 := by
      have := hdual k0 l
      rw [if_neg (Ne.symm hl), ha, smul_dotProduct, single_dotProduct] at this
      simpa [ha0] using this
    have hc1 := (hankel_vanish_fin h4 (fun a1 => φ l (a1, p0.2)) (fun s hs => hcol l p0.2 s hs)
      p0.1 hz).1
    exact hankel_vanish_fin h4 (fun a2 => φ l (⟨1, by omega⟩, a2)) (fun s hs => hrow l _ s hs) p0.2 hc1
  -- the reconstruction identity at those two cells forces two nonzero entries in `c k0`
  have key : ∀ pt : Fin n × Fin n, (∀ l, l ≠ k0 → φ l pt = 0) → pt = p0 := by
    intro pt hpt
    have hr := hrecon pt pt
    rw [if_pos rfl, Finset.sum_eq_single k0 (fun k _ hk => by rw [hpt k hk, zero_mul])
      (by simp)] at hr
    by_contra hne
    rw [ha] at hr
    simp [hne] at hr
  have e1 := key _ (fun l hl => (hvan l hl).1)
  have e2 := key _ (fun l hl => (hvan l hl).2)
  have := e1.trans e2.symm
  simp [Prod.ext_iff, Fin.ext_iff] at this

/-- **The wraparound-safe minimum for `F(2×2, 3×3)` is exactly 17** (`wrap_lower_2d` with `m = 2`, `r = 3`, and
the construction above): Winograd's 16 plus one. -/
theorem f2x2_3x3_wrap_min :
    (∀ {κ : Type} [Fintype κ] [DecidableEq κ] (c : κ → Fin 4 × Fin 4 → ℚ)
        (b : κ → (Fin 3 × Fin 3 → ℚ) → ℚ) (lam : Fin 2 × Fin 2 → κ → ℚ),
        (∀ k, (∃ (i : Fin 4 × Fin 4) (a : ℚ), c k = a • Pi.single i (1 : ℚ)) ∨ ∑ i, c k i = 0) →
        (∀ (x : Fin 4 × Fin 4 → ℚ) (w : Fin 3 × Fin 3 → ℚ) (j : Fin 2 × Fin 2),
          ∑ k, lam j k * (c k ⬝ᵥ x) * b k w =
            ∑ t : Fin 3 × Fin 3, w t * x (⟨j.1 + t.1, by omega⟩, ⟨j.2 + t.2, by omega⟩)) →
        17 ≤ Fintype.card κ) ∧
    Fintype.card (Option (Fin 4 × Fin 4)) = 17 := by
  refine ⟨fun c b lam hc hex => ?_, by simp⟩
  have := wrap_lower_2d (m := 2) (r := 3) (n := 4) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    c b lam hc hex
  simpa using this

end WrapClass
