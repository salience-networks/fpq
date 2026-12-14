import Mathlib
import Proofs.Wrap

/-!
# Correctness of one dynamic-grid int8 convolution tile

An output tile of a convolution (up to 6 adjacent output pixels, all output channels) is evaluated by the
qnative kernel (`research/qnative/runtime/q8_kernels.h`) as follows.

* Every input value `x k` read by any output of the tile lies in `[lo, hi]`: the kernel takes `lo`/`hi` over the
  union of the tile's receptive fields, with padding counted as 0.
* The tile grid has a scale `S > 0` with `hi ≤ lo + 255·S`. Its integer zero point `zp` is a nearest integer
  of `-lo/S`.
* The activation codes are `q k = clamp(n k + zp, 0, 255)`, where `n k` is a nearest integer of `x k / S`.
  The hardware rounds half to even, but any rule that picks a nearest integer works.
* The weight codes are `w k ∈ [-128, 127]`, with one scale `sw` per output channel.
* An int32 VNNI lane accumulates `q k * w k` with two's-complement wraparound.
* The epilogue computes `S·sw·(acc - zp·Σ w) + b`.

Main results:
* `dequant_factor`: the epilogue formula equals the dot product of the dequantized operands, exactly, in any
  commutative ring.
* `code_err` and `quant_err`: the dynamic grid's rounding error is at most `S/2`, clamping included.
* `tile_output_error`: for `K ≤ 65793` taps, the kernel's output differs from the real-arithmetic output with
  the same weights by at most `S/2 · |sw| · Σ |w k|`.
-/

open Finset

namespace Q8

/-- Saturating conversion to an unsigned 8-bit code. -/
def clamp8 (m : ℤ) : ℤ := max 0 (min 255 m)

theorem clamp8_range (m : ℤ) : 0 ≤ clamp8 m ∧ clamp8 m ≤ 255 := by
  unfold clamp8
  constructor
  · exact le_max_left _ _
  · exact max_le (by norm_num) (min_le_left _ _)

/-- The zero-point factorization: the integer GEMM plus the epilogue computes the dot product of the
dequantized operands exactly. -/
theorem dequant_factor {R : Type*} [CommRing R] {ι : Type*} (s : Finset ι) (q w : ι → R)
    (S sw zp b : R) :
    S * sw * ((∑ k ∈ s, q k * w k) - zp * ∑ k ∈ s, w k) + b
      = (∑ k ∈ s, (S * (q k - zp)) * (sw * w k)) + b := by
  congr 1
  rw [mul_sum, ← sum_sub_distrib, mul_sum]
  refine sum_congr rfl fun k _ => ?_
  ring

/-- Rounding error of the grid in units of the scale: with `u = x/S` and `l = lo/S`, the dequantized code
`clamp(n + zp, 0, 255) - zp` is within `1/2` of `u`, including when the code saturates. -/
theorem code_err (l u : ℝ) (zp n : ℤ) (hl : l ≤ u) (hu : u ≤ l + 255)
    (hzp : |-l - zp| ≤ 1 / 2) (hn : |u - n| ≤ 1 / 2) :
    |((clamp8 (n + zp) : ℤ) : ℝ) - zp - u| ≤ 1 / 2 := by
  unfold clamp8
  rw [abs_le] at hzp hn ⊢
  obtain ⟨h1, h2⟩ := hzp
  obtain ⟨h3, h4⟩ := hn
  rcases le_or_gt 0 (n + zp) with h | h
  · rcases le_or_gt (n + zp) 255 with h' | h'
    · rw [min_eq_right h', max_eq_right h]
      push_cast
      constructor <;> linarith
    · rw [min_eq_left h'.le, max_eq_right (by norm_num)]
      have : (256 : ℝ) ≤ (n : ℝ) + zp := by exact_mod_cast (show (256 : ℤ) ≤ n + zp by omega)
      push_cast
      constructor <;> linarith
  · rw [max_eq_left (show min 255 (n + zp) ≤ 0 from (min_le_right _ _).trans h.le)]
    have : (n : ℝ) + zp ≤ -1 := by exact_mod_cast (show n + zp ≤ -1 by omega)
    push_cast
    constructor <;> linarith

/-- The dynamic grid's rounding error is at most half a step, clamping included. -/
theorem quant_err (S lo hi x : ℝ) (zp n : ℤ) (hS : 0 < S) (hlo : lo ≤ x) (hhi : x ≤ hi)
    (hrange : hi ≤ lo + 255 * S) (hzp : |-lo / S - zp| ≤ 1 / 2) (hn : |x / S - n| ≤ 1 / 2) :
    |S * (((clamp8 (n + zp) : ℤ) : ℝ) - zp) - x| ≤ S / 2 := by
  have hl : lo / S ≤ x / S := div_le_div_of_nonneg_right hlo hS.le
  have hu : x / S ≤ lo / S + 255 := by
    have h : x / S ≤ (lo + 255 * S) / S := div_le_div_of_nonneg_right (hhi.trans hrange) hS.le
    rwa [add_div, mul_div_assoc, div_self hS.ne', mul_one] at h
  have hzp' : |-(lo / S) - zp| ≤ 1 / 2 := by rwa [neg_div] at hzp
  have key := code_err (lo / S) (x / S) zp n hl hu hzp' hn
  have e : S * (((clamp8 (n + zp) : ℤ) : ℝ) - zp) - x
      = S * (((clamp8 (n + zp) : ℤ) : ℝ) - zp - x / S) := by
    field_simp
  rw [e, abs_mul, abs_of_pos hS]
  nlinarith

/-- Elementwise error bounds add up along the dot product. -/
theorem dot_err {ι : Type*} (s : Finset ι) (x d w : ι → ℝ) (E : ℝ)
    (h : ∀ k ∈ s, |d k - x k| ≤ E) :
    |∑ k ∈ s, d k * w k - ∑ k ∈ s, x k * w k| ≤ E * ∑ k ∈ s, |w k| := by
  rw [← sum_sub_distrib, mul_sum]
  calc |∑ k ∈ s, (d k * w k - x k * w k)| ≤ ∑ k ∈ s, |d k * w k - x k * w k| :=
        abs_sum_le_sum_abs _ _
    _ ≤ ∑ k ∈ s, E * |w k| := by
        apply sum_le_sum
        intro k hk
        rw [← sub_mul, abs_mul]
        exact mul_le_mul_of_nonneg_right (h k hk) (abs_nonneg _)

/-- **Tile theorem.** For a tile with `K ≤ 65793` taps whose inputs lie in `[lo, hi]`, the int32 VNNI
accumulation with wraparound plus the epilogue `S·sw·(acc - zp·Σ w) + b` is within `S/2 · |sw| · Σ|w|` of
the real-arithmetic output `Σ x·(sw·w) + b` with the same weights. -/
theorem tile_output_error {K : ℕ} (hK : K ≤ 65793) (x : Fin K → ℝ) (n wq : Fin K → ℤ)
    (S lo hi sw b : ℝ) (zp : ℤ) (hS : 0 < S) (hx : ∀ k, lo ≤ x k ∧ x k ≤ hi)
    (hrange : hi ≤ lo + 255 * S) (hzp : |-lo / S - zp| ≤ 1 / 2) (hn : ∀ k, |x k / S - n k| ≤ 1 / 2)
    (hw : ∀ k, -128 ≤ wq k ∧ wq k ≤ 127) :
    |S * sw * ((Wrap.accum 32 0 ((List.finRange K).map fun k => clamp8 (n k + zp) * wq k) : ℤ) - zp *
        ∑ k, (wq k : ℝ)) + b - (∑ k, x k * (sw * wq k) + b)|
      ≤ S / 2 * |sw| * ∑ k, |(wq k : ℝ)| := by
  set q : Fin K → ℤ := fun k => clamp8 (n k + zp) with hq
  -- 1. the wrapped int32 accumulator holds the exact integer dot product
  have hsum : ((List.finRange K).map fun k => q k * wq k).sum = ∑ k, q k * wq k :=
    (Fin.sum_univ_def _).symm
  have hfit := Wrap.dot_fits_i32 (univ : Finset (Fin K)) wq q (by simpa using hK)
    (fun k _ => hw k) (fun k _ => clamp8_range _)
  have hacc : Wrap.accum 32 0 ((List.finRange K).map fun k => q k * wq k) = ∑ k, q k * wq k := by
    rw [Wrap.accum_exact_i32 _ (by rw [hsum]; simpa [mul_comm] using hfit.1)
      (by rw [hsum]; simpa [mul_comm] using hfit.2), hsum]
  rw [hacc]
  push_cast
  -- 2. zero-point factorization
  rw [dequant_factor]
  -- 3. elementwise rounding error, summed along the dot product
  have hel : ∀ k ∈ (univ : Finset (Fin K)), |S * ((q k : ℝ) - zp) - x k| ≤ S / 2 :=
    fun k _ => quant_err S lo hi (x k) zp (n k) hS (hx k).1 (hx k).2 hrange hzp (hn k)
  have hd := dot_err univ x (fun k => S * ((q k : ℝ) - zp)) (fun k => sw * wq k) (S / 2) hel
  simp only [abs_mul, ← mul_sum] at hd
  have e : ∑ k, S * ((q k : ℝ) - zp) * (sw * wq k) + b - (∑ k, x k * (sw * wq k) + b)
      = ∑ k, S * ((q k : ℝ) - zp) * (sw * wq k) - ∑ k, x k * (sw * wq k) := by ring
  rw [e]
  calc _ ≤ S / 2 * (|sw| * ∑ k, |(wq k : ℝ)|) := hd
    _ = S / 2 * |sw| * ∑ k, |(wq k : ℝ)| := by ring

end Q8
