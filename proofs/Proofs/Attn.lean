import Mathlib
import Proofs.Wrap
import Proofs.Q8
import Proofs.QOnce

/-!
# Int8 attention: the dynamic GEMM and the fused softmax grid (round 7)

`q8_dgemm` (research/qnative/runtime/q8_kernels.h) multiplies two activation operands. The row operand gets a
per-row floor-pinned u8 grid `L + D·c` (`QOnce.floor_grid_err`), the column operand a per-column symmetric s8
grid `E·v`. The kernel accumulates `Σ c·v` exactly in int32 (`QOnce.segment_exact`) and returns
`α·E·(D·acc + L·Σ v)`.

* `dgemm_fold`: that expression is exactly `α·Σ (L + D·c)(E·v)`, the product of the two grid values.
* `sym_grid_err`: the column grid's rounding error is at most `E/2` and its codes lie in `[-127, 127]`.
* `dgemm_error`: the output is within `|α|·Σ (e·|w| + |x|·f + e·f)` of `α·Σ x·w`, where `e`, `f` bound the
  per-element grid errors (`D/2` and `E/2` for the two grids above).
* `smq_grid_err`: the fused softmax writes codes `rne((e - e_min)·255/(e_max - e_min))` and the grid
  `L = e_min/s`, `D = (e_max - e_min)/(255·s)` without ever forming `P = e/s`; this is the floor-pinned grid of
  the row `P` itself, so `|L + D·U - e/s| ≤ D/2`.

Floating-point rounding of the epilogue, of the exp and of the sums is outside this model (as in `QOnce`); the
exp is checked exhaustively instead (research/kernels/exp2_cert.c: relative error ≤ 6.43e-6 on [-86, 0]).
-/

open Finset

namespace Attn

/-- **Two-grid fold** (exact, any commutative ring). Row values `L + D·c k`, column values `E·v k`: the dot
product is `E·(D·Σ c·v + L·Σ v)` — one integer dot product and one column sum. -/
theorem dgemm_fold {R : Type*} [CommRing R] {ι : Type*} (s : Finset ι) (c v : ι → R) (L D E : R) :
    ∑ k ∈ s, (L + D * c k) * (E * v k) = E * (D * ∑ k ∈ s, c k * v k + L * ∑ k ∈ s, v k) := by
  have h : ∀ k ∈ s, (L + D * c k) * (E * v k) = E * D * (c k * v k) + E * L * v k := fun k _ => by ring
  rw [sum_congr rfl h, sum_add_distrib, ← mul_sum, ← mul_sum]
  ring

/-- Error of one product of two rounded operands. -/
theorem prod_err (x w xh wh e f : ℝ) (he : |xh - x| ≤ e) (hf : |wh - w| ≤ f) :
    |xh * wh - x * w| ≤ e * |w| + |x| * f + e * f := by
  have h : xh * wh - x * w = (xh - x) * w + x * (wh - w) + (xh - x) * (wh - w) := by ring
  rw [h]
  have h1 : |(xh - x) * w| ≤ e * |w| := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_right he (abs_nonneg _)
  have h2 : |x * (wh - w)| ≤ |x| * f := by
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left hf (abs_nonneg _)
  have h3 : |(xh - x) * (wh - w)| ≤ e * f := by
    rw [abs_mul]; exact mul_le_mul he hf (abs_nonneg _) ((abs_nonneg _).trans he)
  calc |(xh - x) * w + x * (wh - w) + (xh - x) * (wh - w)|
      ≤ |(xh - x) * w + x * (wh - w)| + |(xh - x) * (wh - w)| := abs_add_le _ _
    _ ≤ |(xh - x) * w| + |x * (wh - w)| + |(xh - x) * (wh - w)| := by
        gcongr; exact abs_add_le _ _
    _ ≤ e * |w| + |x| * f + e * f := by linarith

/-- **Symmetric column grid.** For a column with `max |w| = a > 0`, the step is `E = a/127` and the code is
`round (w/E)`: the code lies in `[-127, 127]` and `|E·code - w| ≤ E/2`. -/
theorem sym_grid_err (w a : ℝ) (ha : 0 < a) (hw : |w| ≤ a) :
    |a / 127 * (round (w / (a / 127)) : ℝ) - w| ≤ a / 127 / 2 ∧
      -127 ≤ round (w / (a / 127)) ∧ round (w / (a / 127)) ≤ 127 := by
  have hE0 : 0 < a / 127 := by positivity
  set E := a / 127 with hE
  set t := w / E with ht
  have hr : |t - round t| ≤ 1 / 2 := abs_sub_round t
  have htb : |t| ≤ 127 := by
    rw [ht, abs_div, abs_of_pos hE0, div_le_iff₀ hE0]
    calc |w| ≤ a := hw
      _ = 127 * E := by rw [hE]; ring
  have hwE : w = E * t := by rw [ht]; field_simp
  obtain ⟨hr1, hr2⟩ := abs_le.mp hr
  obtain ⟨ht1, ht2⟩ := abs_le.mp htb
  refine ⟨?_, ?_, ?_⟩
  · rw [hwE, ← mul_sub, abs_mul, abs_of_pos hE0]
    have : |(round t : ℝ) - t| ≤ 1 / 2 := by rw [abs_sub_comm]; exact hr
    nlinarith
  · have h1 : (-128 : ℝ) < round t := by linarith
    have : (-128 : ℤ) < round t := by exact_mod_cast h1
    omega
  · have h1 : (round t : ℝ) < 128 := by linarith
    have : round t < (128 : ℤ) := by exact_mod_cast h1
    omega

/-- **Dynamic GEMM theorem.** One output of `q8_dgemm` over `K ≤ 65793` products: row values `x k` with u8
codes `c k` on the row grid `(L, D)` (error `e k`), column values `w k` with s8 codes `v k` on the column grid
`E` (error `f k`). The kernel's `α·E·(D·acc + L·Σ v)`, with `acc` the wrapped int32 accumulation, is within
`|α|·Σ (e k·|w k| + |x k|·f k + e k·f k)` of `α·Σ x·w`. -/
theorem dgemm_error {K : ℕ} (hK : K ≤ 65793) (x w e f : Fin K → ℝ) (c v : Fin K → ℤ) (L D E α : ℝ)
    (hc : ∀ k, 0 ≤ c k ∧ c k ≤ 255) (hv : ∀ k, -128 ≤ v k ∧ v k ≤ 127)
    (hx : ∀ k, |L + D * c k - x k| ≤ e k) (hw : ∀ k, |E * v k - w k| ≤ f k) :
    |α * (E * (D * ((Wrap.accum 32 0 ((List.finRange K).map fun k => c k * v k) : ℤ) : ℝ) +
        L * ∑ k, (v k : ℝ))) - α * ∑ k, x k * w k|
      ≤ |α| * ∑ k, (e k * |w k| + |x k| * f k + e k * f k) := by
  rw [QOnce.segment_exact hK c v hc hv]
  push_cast
  rw [← dgemm_fold univ (fun k => (c k : ℝ)) (fun k => (v k : ℝ)) L D E, ← mul_sub, abs_mul,
    ← sum_sub_distrib]
  gcongr
  calc |∑ k, ((L + D * (c k : ℝ)) * (E * (v k : ℝ)) - x k * w k)|
      ≤ ∑ k, |(L + D * (c k : ℝ)) * (E * (v k : ℝ)) - x k * w k| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ k, (e k * |w k| + |x k| * f k + e k * f k) :=
        sum_le_sum fun k _ => prod_err _ _ _ _ _ _ (hx k) (hw k)

/-- **Fused softmax grid.** Row values `e` in `[e_min, e_max]` (`e_min < e_max`), sum `s > 0`. The codes
`clamp8 n` with `n` a nearest integer of `(e - e_min)·255/(e_max - e_min)` and the grid `L = e_min/s`,
`D = (e_max - e_min)/(255·s)` approximate `P = e/s` within `D/2`: the floor-pinned grid of `P`'s row, built
without dividing by `s`. -/
theorem smq_grid_err (emin emax e s : ℝ) (n : ℤ) (hs : 0 < s) (hlt : emin < emax) (h1 : emin ≤ e)
    (h2 : e ≤ emax) (hn : |(e - emin) * 255 / (emax - emin) - n| ≤ 1 / 2) :
    |emin / s + (emax - emin) / (255 * s) * ((Q8.clamp8 n : ℤ) : ℝ) - e / s| ≤ (emax - emin) / (255 * s) / 2 := by
  have hD : (emax - emin) / (255 * s) = (emax / s - emin / s) / 255 := by field_simp
  have hq : (e / s - emin / s) / ((emax / s - emin / s) / 255) = (e - emin) * 255 / (emax - emin) := by
    have : emax - emin ≠ 0 := by linarith
    field_simp
  rw [hD]
  refine QOnce.floor_grid_err (emin / s) (emax / s) (e / s) _ n rfl ?_ ?_ ?_ ?_
  · exact div_lt_div_of_pos_right hlt hs
  · exact div_le_div_of_nonneg_right h1 hs.le
  · exact div_le_div_of_nonneg_right h2 hs.le
  · rw [hq]; exact hn

end Attn
