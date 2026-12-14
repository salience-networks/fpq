import Mathlib

/-!
# Wraparound accumulation is exact when the final sum fits

The non-saturating dot-product instructions used by the kernels (`vpdpbusd`, `vpdpbssd`, `vpdpwssd`, ...)
update every 32-bit lane as `acc ← wrap₃₂ (acc + Σⱼ aⱼ bⱼ)`, where `wrap₃₂` is two's-complement
wraparound. We model the signed lane value as `Int.bmod x (2^n)`.

Main facts:
* `accum_eq_wrap_sum`: a chain of wrapped additions equals the wrapped *exact* sum, so intermediate
  overflow is harmless;
* `accum_exact`: if the exact final sum lies in the signed `n`-bit range, the register holds it exactly;
* `dot_fits_i32`: a `u8 × s8` dot product of length `K ≤ 65793` always fits in `i32`.
-/

open Finset

namespace Wrap

/-- Two's-complement wraparound to `n` bits, as the signed representative in `[-2^(n-1), 2^(n-1))`. -/
def wrap (n : ℕ) (x : ℤ) : ℤ := Int.bmod x (2 ^ n)

/-- A register lane after adding the increments `ds` one by one with wraparound. -/
def accum (n : ℕ) (acc : ℤ) : List ℤ → ℤ
  | [] => acc
  | d :: ds => accum n (wrap n (acc + d)) ds

theorem wrap_wrap (n : ℕ) (x : ℤ) : wrap n (wrap n x) = wrap n x := by
  simp [wrap, Int.bmod_bmod]

/-- Intermediate wraparound is invisible: the lane equals the wrapped exact sum. -/
theorem accum_eq_wrap_sum (n : ℕ) (acc : ℤ) (ds : List ℤ) (hacc : wrap n acc = acc) :
    accum n acc ds = wrap n (acc + ds.sum) := by
  induction ds generalizing acc with
  | nil => simpa [accum] using hacc.symm
  | cons d ds ih =>
    simp only [accum, List.sum_cons]
    rw [ih (wrap n (acc + d)) (wrap_wrap n _)]
    simp only [wrap]
    rw [Int.bmod_add_bmod, add_assoc]

/-- If the exact result is representable, the register holds exactly the exact result. -/
theorem accum_exact (n : ℕ) (acc : ℤ) (ds : List ℤ) (hacc : wrap n acc = acc)
    (h1 : -((2 ^ n : ℕ) / 2 : ℤ) ≤ acc + ds.sum) (h2 : acc + ds.sum < ((2 ^ n : ℕ) + 1) / 2) :
    accum n acc ds = acc + ds.sum := by
  rw [accum_eq_wrap_sum n acc ds hacc]
  exact Int.bmod_eq_of_le h1 h2

/-- The 32-bit instance with concrete bounds. -/
theorem accum_exact_i32 (ds : List ℤ) (h1 : -2147483648 ≤ ds.sum) (h2 : ds.sum < 2147483648) :
    accum 32 0 ds = ds.sum := by
  have h := accum_exact 32 0 ds (by decide) (by push_cast; norm_num; omega) (by push_cast; norm_num; omega)
  simpa using h

/-- Generic bound: `|Σ wᵢ xᵢ| ≤ |s| · A · B` when `|wᵢ| ≤ A`, `|xᵢ| ≤ B`. -/
theorem abs_dot_le {ι : Type*} (s : Finset ι) (w x : ι → ℤ) (A B : ℤ)
    (hw : ∀ i ∈ s, |w i| ≤ A) (hx : ∀ i ∈ s, |x i| ≤ B) :
    |∑ i ∈ s, w i * x i| ≤ s.card * (A * B) := by
  calc |∑ i ∈ s, w i * x i| ≤ ∑ i ∈ s, |w i * x i| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ s, A * B := by
        apply sum_le_sum
        intro i hi
        rw [abs_mul]
        exact mul_le_mul (hw i hi) (hx i hi) (abs_nonneg _) (le_trans (abs_nonneg _) (hw i hi))
    _ = s.card * (A * B) := by rw [sum_const, nsmul_eq_mul]

/-- A `u8 × s8` dot product of length at most 65793 never leaves the `i32` range
(`65793 · 128 · 255 = 2147483520 < 2^31 = 2147483648`). -/
theorem dot_fits_i32 {ι : Type*} (s : Finset ι) (w x : ι → ℤ) (hK : s.card ≤ 65793)
    (hw : ∀ i ∈ s, -128 ≤ w i ∧ w i ≤ 127) (hx : ∀ i ∈ s, 0 ≤ x i ∧ x i ≤ 255) :
    -2147483648 ≤ ∑ i ∈ s, w i * x i ∧ ∑ i ∈ s, w i * x i < 2147483648 := by
  have hb := abs_dot_le s w x 128 255
    (fun i hi => abs_le.mpr ⟨by linarith [(hw i hi).1], by linarith [(hw i hi).2]⟩)
    (fun i hi => abs_le.mpr ⟨by linarith [(hx i hi).1], (hx i hi).2⟩)
  have hc : (s.card : ℤ) * (128 * 255) ≤ 65793 * (128 * 255) := by
    have : (s.card : ℤ) ≤ 65793 := by exact_mod_cast hK
    nlinarith
  constructor <;> [linarith [neg_abs_le (∑ i ∈ s, w i * x i)]; linarith [le_abs_self (∑ i ∈ s, w i * x i)]]

end Wrap
