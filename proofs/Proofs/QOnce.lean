import Mathlib
import Proofs.Wrap
import Proofs.Q8

/-!
# Floor-pinned quantize-once int8 arithmetic (qnative `q8_once`)

This file proves the arithmetic behind `research/qnative/q8plan.py` and the quantize-once paths of
`research/qnative/runtime/q8_kernels.h`.

**Representation.** An activation tensor produced by an int8 convolution is stored once, by its producer, as
u8 codes `U` with one step `D > 0` per pixel. The grid is pinned at a static floor `L < 0` that the producing
activation function provably never crosses: `x ≈ L + D·U`. For SiLU, `L = -0.28` (`silu_floor`). A
post-activation residual sum `silu(z) + r` has floor `L + L_r`. The producer picks
`D = (max(m, 0) - L)/255`, where `m` is the pixel's largest output, so the grid always contains `0`.

**Weight conversion.** For a consumer with int8 weight codes `wq` and per-output-channel scale `sw`, the floor
moves into the bias at conversion time: `b' = b + sw·L·Σ wq` (`floor_fold`). The kernel then computes
`z = sw·Δ·acc + b'` with an exact int32 accumulator `acc = Σ U·wq` (`Wrap.accum_exact_i32`).

**Consumers.**
* A 1x1 conv uses the producer's codes as GEMM rows, with zero copies. When the input is a concatenation of
  several producers, it accumulates each producer segment separately (split-K) and scales each by that
  segment's own step (`splitK_error`).
* A KxK conv takes `D_T = max D` over a tile's receptive field. It re-grids each pixel's codes with one
  rounding multiply-high, `U' = (U·M + 2^14) >> 15`, where `M = min(2^15 - 1, round(2^15·D/D_T))`
  (`vpmulhrsw`). This never saturates (`regrid_le_255`), is the identity on the pixel that sets `D_T`
  (`regrid_identity`), and costs at most `D_T/2 + 255·D_T/2^15` (`regrid_err`). Padding takes the code
  `round(-L/D_T)`, which fits in u8 because `0` is in every producer's range (`pad_code`).

**Main results.**
* `silu_floor`: `-0.28 ≤ z·σ(z)` for every real `z`.
* `floor_grid_err`: the producer's floor-pinned code is within `D/2` of the value and never saturates.
* `layer_error`: the kernel's output for one accumulation segment differs from real arithmetic by at most
  `|sw|·Σ|wq_k|·e_k`, where `e_k` bounds the grid error of tap `k`.
* `splitK_error`: the same bound for a concatenated input, summed segment by segment.
* `pointwise_error` and `kxk_error`: the instances for the two consumer kinds.
-/

open Finset

namespace QOnce

/-! ## 1. The certified floor -/

/-- SiLU, `z·σ(z) = z / (1 + e^{-z})`. -/
noncomputable def silu (z : ℝ) : ℝ := z / (1 + Real.exp (-z))

/-- **SiLU floor.** SiLU never goes below `-0.28`. Its true minimum is `-0.27846…`, at `z = -1.27846…`.
For `z < 0`, write `u = -z` and use the degree-5 Taylor lower bound of `e^u`. -/
theorem silu_floor (z : ℝ) : -(28 / 100 : ℝ) ≤ silu z := by
  unfold silu
  have hpos : 0 < 1 + Real.exp (-z) := by positivity
  rw [le_div_iff₀ hpos]
  rcases le_or_gt 0 z with hz | hz
  · nlinarith [Real.exp_pos (-z)]
  · have hu0 : 0 ≤ -z := by linarith
    have ht := Real.sum_le_exp_of_nonneg hu0 6
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial, Nat.cast_mul,
      Nat.cast_one, Nat.succ_eq_add_one, pow_zero, pow_one] at ht
    norm_num at ht
    nlinarith [sq_nonneg (-z - 1.28), mul_nonneg hu0 (sq_nonneg (-z - 1.28)),
      mul_nonneg (mul_nonneg hu0 hu0) (sq_nonneg (-z - 1.28)), pow_nonneg hu0 3, pow_nonneg hu0 4,
      pow_nonneg hu0 5]

/-- The bounded correction of the GCE activation: `phi t = t / (1 + e^t)`. -/
noncomputable def phi (t : ℝ) : ℝ := t / (1 + Real.exp t)

/-- **GCE split.** `silu z = max(z, 0) - phi |z|` for every real `z`. SiLU is ReLU minus an even, bounded
correction, so the runtime evaluates only `phi` (on `|z|`) and an absolute error in `phi` is the same absolute
error in the activation. -/
theorem silu_split (z : ℝ) : silu z = max z 0 - phi |z| := by
  unfold silu phi
  rcases le_or_gt 0 z with h | h
  · rw [max_eq_left h, abs_of_nonneg h, Real.exp_neg]
    have h1 : 0 < Real.exp z := Real.exp_pos z
    have h2 : (1 + Real.exp z) ≠ 0 := by positivity
    have h3 : (1 + (Real.exp z)⁻¹) ≠ 0 := by positivity
    field_simp
    ring
  · rw [max_eq_right h.le, abs_of_neg h, zero_sub, neg_div, neg_neg]

/-- `phi` is bounded on `t ≥ 0`: `0 ≤ phi t ≤ 28/100`. With `silu_split` and `silu_floor`, the correction is
`phi t = -silu (-t)`. -/
theorem phi_bounds (t : ℝ) (ht : 0 ≤ t) : 0 ≤ phi t ∧ phi t ≤ 28 / 100 := by
  have hs : phi t = -silu (-t) := by
    have := silu_split (-t)
    rw [max_eq_right (by linarith), abs_neg, abs_of_nonneg ht] at this
    linarith
  refine ⟨div_nonneg ht (by positivity), ?_⟩
  rw [hs]
  linarith [silu_floor (-t)]

/-- The even part of SiLU: `psi t = t/2 - phi t` (equal to `(t/2)·tanh(t/2)`). -/
noncomputable def psi (t : ℝ) : ℝ := t / 2 - phi t

/-- **GCE-2 split.** `silu z = z/2 + psi |z|` for every real `z`: SiLU is half the identity plus an even
function. The GCE-2 kernel therefore evaluates a polynomial in `|z|` and finishes with a single fused
multiply-add `z·(1/2) + P(|z|)`, with no `max(z, 0)` and no subtraction. Because `psi t - t/2 = -phi t` is
bounded by `phi_bounds`, the last segment can be the line `t/2 - c` for every `t` above its start, so the
argument is never clamped either. -/
theorem silu_psi_split (z : ℝ) : silu z = z / 2 + psi |z| := by
  rw [silu_split, psi]
  rcases le_or_gt 0 z with h | h
  · rw [max_eq_left h, abs_of_nonneg h]; ring
  · rw [max_eq_right h.le, abs_of_neg h]; ring

/-- The linear tail of GCE-2: on any `t ≥ 0` the line `t/2 - c` is within `max(c, phi t - c)` of
`psi t`, so a tail starting where `phi ≤ 2c` costs at most `c`. -/
theorem psi_tail (t c : ℝ) (hc : 0 ≤ c) (ht : 0 ≤ t) (hphi : phi t ≤ 2 * c) : |psi t - (t / 2 - c)| ≤ c := by
  have h0 := (phi_bounds t ht).1
  rw [psi, abs_le]
  constructor <;> linarith

/-- A post-activation residual sum keeps a floor: the sum of the two floors. -/
theorem residual_floor (y r L Lr : ℝ) (hy : L ≤ y) (hr : Lr ≤ r) : L + Lr ≤ y + r := add_le_add hy hr

/-! ## 2. The producer's floor-pinned grid -/

/-- **Producer grid.** A pixel's values lie in `[L, m]` with `L < m`. Take the step `D = (m - L)/255` and the
code `U = clamp8(n)`, where `n` is a nearest integer of `(y - L)/D`. Then `U ∈ [0, 255]` and
`|L + D·U - y| ≤ D/2`, so the clamp never cuts. -/
theorem floor_grid_err (L m y D : ℝ) (n : ℤ) (hD : D = (m - L) / 255) (hLm : L < m) (hLy : L ≤ y)
    (hym : y ≤ m) (hn : |(y - L) / D - n| ≤ 1 / 2) :
    |L + D * ((Q8.clamp8 n : ℤ) : ℝ) - y| ≤ D / 2 := by
  have hDpos : 0 < D := by rw [hD]; linarith
  have hu0 : (0 : ℝ) ≤ (y - L) / D := div_nonneg (by linarith) hDpos.le
  have hu1 : (y - L) / D ≤ 0 + 255 := by
    rw [div_le_iff₀ hDpos, hD]
    linarith
  have key := Q8.code_err 0 ((y - L) / D) 0 n hu0 hu1 (by norm_num) hn
  simp only [add_zero, Int.cast_zero, sub_zero] at key
  have e : L + D * ((Q8.clamp8 n : ℤ) : ℝ) - y = D * (((Q8.clamp8 n : ℤ) : ℝ) - (y - L) / D) := by
    field_simp
    ring
  rw [e, abs_mul, abs_of_pos hDpos]
  nlinarith [abs_nonneg (((Q8.clamp8 n : ℤ) : ℝ) - (y - L) / D)]

/-- Every producer step is at least `-L/255`, because the producer's range always contains `0`. -/
theorem step_ge (L m : ℝ) (hm : 0 ≤ max m 0) : -L / 255 ≤ (max m 0 - L) / 255 := by
  have : (0 : ℝ) ≤ max m 0 := le_max_right _ _
  linarith [div_le_div_of_nonneg_right (show -L ≤ max m 0 - L by linarith) (by norm_num : (0 : ℝ) ≤ 255)]

/-! ## 3. Padding on the tile grid -/

/-- **Padding code.** A tile step `D_T ≥ -L/255` (true for any maximum of producer steps, `step_ge`) puts
`0` on the tile's range. The nearest integer `n` of `-L/D_T` is therefore a valid u8 code, and it encodes `0`
within half a step. -/
theorem pad_code (L DT : ℝ) (n : ℤ) (hL : L < 0) (hDT : -L / 255 ≤ DT)
    (hn : |-L / DT - n| ≤ 1 / 2) : 0 ≤ n ∧ n ≤ 255 ∧ |L + DT * n| ≤ DT / 2 := by
  have hDTpos : 0 < DT := lt_of_lt_of_le (by linarith) hDT
  have hq0 : 0 < -L / DT := div_pos (by linarith) hDTpos
  have hq1 : -L / DT ≤ 255 := by
    rw [div_le_iff₀ hDTpos]
    have := (div_le_iff₀ (by norm_num : (0 : ℝ) < 255)).mp hDT
    linarith
  rw [abs_le] at hn
  refine ⟨?_, ?_, ?_⟩
  · have h : (-1 : ℝ) < n := by linarith
    have : (-1 : ℤ) < n := by exact_mod_cast h
    omega
  · have h : (n : ℝ) < 256 := by linarith
    have : n < 256 := by exact_mod_cast h
    omega
  · have e : L + DT * n = DT * (n - -L / DT) := by field_simp; ring
    rw [e, abs_mul, abs_of_pos hDTpos]
    have : |(n : ℝ) - -L / DT| ≤ 1 / 2 := abs_le.mpr ⟨by linarith, by linarith⟩
    nlinarith

/-! ## 4. Code-to-code re-grid with one rounding multiply-high -/

/-- `vpmulhrsw` on non-negative operands: `(a·b + 2^14) >> 15`. -/
def mulhrs (a b : ℕ) : ℕ := (a * b + 16384) / 32768

/-- No saturation: a u8 code times any 15-bit multiplier stays a u8 code. -/
theorem regrid_le_255 (q M : ℕ) (hq : q ≤ 255) (hM : M ≤ 32767) : mulhrs q M ≤ 255 := by
  unfold mulhrs
  have : q * M ≤ 255 * 32767 := Nat.mul_le_mul hq hM
  omega

/-- The largest multiplier is the identity on u8 codes, so the pixel that sets the tile step keeps its codes
exactly. -/
theorem regrid_identity (q : ℕ) (hq : q ≤ 255) : mulhrs q 32767 = q := by
  unfold mulhrs
  omega

/-- `mulhrs` rounds correctly in units of `2^-15`. -/
theorem mulhrs_round (q M : ℕ) : |(mulhrs q M : ℝ) * 32768 - (q : ℝ) * M| ≤ 16384 := by
  unfold mulhrs
  have h1 : ((q * M + 16384) / 32768) * 32768 ≤ q * M + 16384 := Nat.div_mul_le_self _ _
  have h2 : q * M + 16384 < ((q * M + 16384) / 32768) * 32768 + 32768 := by
    have := Nat.lt_div_mul_add (a := q * M + 16384) (b := 32768) (by norm_num)
    linarith
  have h1' : (((q * M + 16384) / 32768 : ℕ) : ℝ) * 32768 ≤ (q : ℝ) * M + 16384 := by exact_mod_cast h1
  have h2' : (q : ℝ) * M + 16384 < (((q * M + 16384) / 32768 : ℕ) : ℝ) * 32768 + 32768 := by
    exact_mod_cast h2
  rw [abs_le]
  constructor <;> linarith

/-- The kernel's multiplier `M = min(2^15 - 1, round(2^15·D/D_T))` lies within 1 of `2^15·D/D_T` whenever
`0 < D ≤ D_T`. -/
theorem kernel_multiplier (D DT : ℝ) (r : ℤ) (hD : 0 < D) (hDT : D ≤ DT)
    (hr : |32768 * D / DT - r| ≤ 1 / 2) :
    0 ≤ min 32767 r ∧ min 32767 r ≤ 32767 ∧ |((min 32767 r : ℤ) : ℝ) - 32768 * D / DT| ≤ 1 := by
  have hDTpos : 0 < DT := lt_of_lt_of_le hD hDT
  have hx0 : 0 < 32768 * D / DT := by positivity
  have hx1 : 32768 * D / DT ≤ 32768 := by
    rw [div_le_iff₀ hDTpos]
    linarith
  rw [abs_le] at hr
  obtain ⟨hr1, hr2⟩ := hr
  have hr0 : (0 : ℤ) ≤ r := by
    have : (-1 : ℝ) < r := by linarith
    exact_mod_cast (show (-1 : ℤ) < r by exact_mod_cast this)
  refine ⟨le_min (by norm_num) hr0, min_le_left _ _, ?_⟩
  rcases le_or_gt r 32767 with h | h
  · rw [min_eq_right h]
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · rw [min_eq_left h.le]
    have : (32768 : ℝ) ≤ r := by exact_mod_cast (show (32768 : ℤ) ≤ r by omega)
    push_cast
    exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- **Re-grid error.** Moving a code `q` from step `D` to the tile step `D_T` costs at most
`D_T/2 + 255·D_T/2^15`. -/
theorem regrid_err (q M : ℕ) (D DT : ℝ) (hq : q ≤ 255) (hDT : 0 < DT)
    (hM : |(M : ℝ) - 32768 * D / DT| ≤ 1) :
    |DT * (mulhrs q M : ℝ) - D * q| ≤ DT / 2 + 255 * DT / 32768 := by
  have hr := mulhrs_round q M
  have e : DT * (mulhrs q M : ℝ) - D * q
      = DT / 32768 * ((mulhrs q M : ℝ) * 32768 - (q : ℝ) * M) + (q : ℝ) * (DT / 32768) * ((M : ℝ) - 32768 * D / DT) := by
    field_simp
    ring
  have hq' : (q : ℝ) ≤ 255 := by exact_mod_cast hq
  have hq0 : (0 : ℝ) ≤ q := Nat.cast_nonneg q
  rw [e]
  calc _ ≤ |DT / 32768 * ((mulhrs q M : ℝ) * 32768 - (q : ℝ) * M)| +
        |(q : ℝ) * (DT / 32768) * ((M : ℝ) - 32768 * D / DT)| := abs_add_le _ _
    _ = DT / 32768 * |(mulhrs q M : ℝ) * 32768 - (q : ℝ) * M| +
        (q : ℝ) * (DT / 32768) * |(M : ℝ) - 32768 * D / DT| := by
        rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < DT / 32768),
          abs_of_nonneg hq0]
    _ ≤ DT / 32768 * 16384 + 255 * (DT / 32768) * 1 := by
        gcongr
    _ = DT / 2 + 255 * DT / 32768 := by ring

/-- One tap of a KxK consumer. The producer's code `q` has error at most `D/2`. After re-gridding to the tile
step it has error at most `D/2 + D_T/2 + 255·D_T/2^15`. -/
theorem tap_err (L x D DT : ℝ) (q M : ℕ) (hq : q ≤ 255) (hDT : 0 < DT)
    (hM : |(M : ℝ) - 32768 * D / DT| ≤ 1) (hprod : |L + D * q - x| ≤ D / 2) :
    |L + DT * (mulhrs q M : ℝ) - x| ≤ D / 2 + (DT / 2 + 255 * DT / 32768) := by
  have h := regrid_err q M D DT hq hDT hM
  calc |L + DT * (mulhrs q M : ℝ) - x| = |(DT * (mulhrs q M : ℝ) - D * q) + (L + D * q - x)| := by ring_nf
    _ ≤ |DT * (mulhrs q M : ℝ) - D * q| + |L + D * q - x| := abs_add_le _ _
    _ ≤ (DT / 2 + 255 * DT / 32768) + D / 2 := add_le_add h hprod
    _ = D / 2 + (DT / 2 + 255 * DT / 32768) := by ring

/-! ## 5. Weight conversion: the floor folds into the bias -/

/-- **Floor fold** (exact, any commutative ring). With per-output-channel scale `sw` and the converted bias
`b' = b + sw·L·Σ w`, the kernel's `sw·Δ·Σ c·w + b'` equals the real dot product with the grid values
`L + Δ·c`. -/
theorem floor_fold {R : Type*} [CommRing R] {ι : Type*} (s : Finset ι) (c w : ι → R) (L Δ sw b : R) :
    sw * (Δ * ∑ k ∈ s, c k * w k) + (b + sw * L * ∑ k ∈ s, w k)
      = ∑ k ∈ s, (L + Δ * c k) * (sw * w k) + b := by
  have h : ∀ k ∈ s, (L + Δ * c k) * (sw * w k) = sw * L * w k + sw * Δ * (c k * w k) := fun k _ => by ring
  rw [sum_congr rfl h, sum_add_distrib, ← mul_sum, ← mul_sum]
  ring

/-! ## 6. Layer theorems -/

/-- The int32 accumulation of one segment of `K ≤ 65793` u8 × s8 products is exact. -/
theorem segment_exact {K : ℕ} (hK : K ≤ 65793) (c wq : Fin K → ℤ) (hc : ∀ k, 0 ≤ c k ∧ c k ≤ 255)
    (hw : ∀ k, -128 ≤ wq k ∧ wq k ≤ 127) :
    Wrap.accum 32 0 ((List.finRange K).map fun k => c k * wq k) = ∑ k, c k * wq k := by
  have hsum : ((List.finRange K).map fun k => c k * wq k).sum = ∑ k, c k * wq k :=
    (Fin.sum_univ_def _).symm
  have hfit := Wrap.dot_fits_i32 (univ : Finset (Fin K)) wq c (by simpa using hK) (fun k _ => hw k)
    (fun k _ => hc k)
  rw [Wrap.accum_exact_i32 _ (by rw [hsum]; simpa [mul_comm] using hfit.1)
    (by rw [hsum]; simpa [mul_comm] using hfit.2), hsum]

/-- **Segment theorem.** A segment of `K ≤ 65793` taps has u8 codes `c k` on a grid `(L, Δ)` with per-tap
error `|L + Δ·c k - x k| ≤ e k`. The kernel computes `sw·Δ·acc + b'` with the wrapped int32 accumulator
`acc` and the converted bias `b' = b + sw·L·Σ wq`. Its result is within `|sw|·Σ|wq k|·e k` of the
real-arithmetic output `Σ x·(sw·wq) + b`. -/
theorem layer_error {K : ℕ} (hK : K ≤ 65793) (x e : Fin K → ℝ) (c wq : Fin K → ℤ) (L Δ sw b : ℝ)
    (hc : ∀ k, 0 ≤ c k ∧ c k ≤ 255) (hw : ∀ k, -128 ≤ wq k ∧ wq k ≤ 127)
    (herr : ∀ k, |L + Δ * c k - x k| ≤ e k) :
    |sw * (Δ * ((Wrap.accum 32 0 ((List.finRange K).map fun k => c k * wq k) : ℤ) : ℝ)) +
        (b + sw * L * ∑ k, (wq k : ℝ)) - (∑ k, x k * (sw * wq k) + b)|
      ≤ |sw| * ∑ k, |(wq k : ℝ)| * e k := by
  rw [segment_exact hK c wq hc hw]
  push_cast
  rw [floor_fold]
  have e1 : ∑ k, (L + Δ * (c k : ℝ)) * (sw * wq k) + b - (∑ k, x k * (sw * wq k) + b)
      = ∑ k, ((L + Δ * (c k : ℝ)) - x k) * (sw * wq k) := by
    rw [add_sub_add_right_eq_sub, ← sum_sub_distrib]
    refine sum_congr rfl fun k _ => ?_
    ring
  rw [e1, mul_sum]
  calc |∑ k, ((L + Δ * (c k : ℝ)) - x k) * (sw * wq k)|
      ≤ ∑ k, |((L + Δ * (c k : ℝ)) - x k) * (sw * wq k)| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ k, |sw| * (|(wq k : ℝ)| * e k) := by
        apply sum_le_sum
        intro k _
        rw [abs_mul, abs_mul]
        have := herr k
        have h0 : 0 ≤ |sw| * |(wq k : ℝ)| := by positivity
        nlinarith [abs_nonneg ((L + Δ * (c k : ℝ)) - x k)]

/-- **Split-K theorem** (a concatenated input). Segment `s` has its own taps, codes, floor `L s` and step
`Δ s`, and is accumulated exactly on its own. The kernel computes `sw·Σ_s Δ s·acc s + b'`, where
`b' = b + sw·Σ_s L s·Σ wq`. Its error is the sum of the segment bounds. -/
theorem splitK_error {S : ℕ} (K : Fin S → ℕ) (hK : ∀ s, K s ≤ 65793) (x e : ∀ s, Fin (K s) → ℝ)
    (c wq : ∀ s, Fin (K s) → ℤ) (L Δ : Fin S → ℝ) (sw b : ℝ)
    (hc : ∀ s k, 0 ≤ c s k ∧ c s k ≤ 255) (hw : ∀ s k, -128 ≤ wq s k ∧ wq s k ≤ 127)
    (herr : ∀ s k, |L s + Δ s * c s k - x s k| ≤ e s k) :
    |sw * ∑ s, Δ s * ((Wrap.accum 32 0 ((List.finRange (K s)).map fun k => c s k * wq s k) : ℤ) : ℝ) +
        (b + sw * ∑ s, L s * ∑ k, (wq s k : ℝ)) - (∑ s, ∑ k, x s k * (sw * wq s k) + b)|
      ≤ |sw| * ∑ s, ∑ k, |(wq s k : ℝ)| * e s k := by
  have hseg := fun s => layer_error (hK s) (x s) (e s) (c s) (wq s) (L s) (Δ s) sw 0 (hc s) (hw s) (herr s)
  have e1 : sw * ∑ s, Δ s * ((Wrap.accum 32 0 ((List.finRange (K s)).map fun k => c s k * wq s k) : ℤ) : ℝ) +
        (b + sw * ∑ s, L s * ∑ k, (wq s k : ℝ)) - (∑ s, ∑ k, x s k * (sw * wq s k) + b)
      = ∑ s, (sw * (Δ s * ((Wrap.accum 32 0 ((List.finRange (K s)).map fun k => c s k * wq s k) : ℤ) : ℝ)) +
        (0 + sw * L s * ∑ k, (wq s k : ℝ)) - (∑ k, x s k * (sw * wq s k) + 0)) := by
    simp only [zero_add, add_zero, sum_sub_distrib, sum_add_distrib, mul_sum, mul_assoc]
    ring
  rw [e1, mul_sum]
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s _ => hseg s)

/-- **1x1 consumer.** It reads the producer's codes directly, so every tap's error is half of that pixel's
producer step. -/
theorem pointwise_error {K : ℕ} (hK : K ≤ 65793) (x : Fin K → ℝ) (c wq : Fin K → ℤ) (L D sw b : ℝ)
    (hc : ∀ k, 0 ≤ c k ∧ c k ≤ 255) (hw : ∀ k, -128 ≤ wq k ∧ wq k ≤ 127)
    (hprod : ∀ k, |L + D * c k - x k| ≤ D / 2) :
    |sw * (D * ((Wrap.accum 32 0 ((List.finRange K).map fun k => c k * wq k) : ℤ) : ℝ)) +
        (b + sw * L * ∑ k, (wq k : ℝ)) - (∑ k, x k * (sw * wq k) + b)|
      ≤ D / 2 * |sw| * ∑ k, |(wq k : ℝ)| := by
  have h := layer_error hK x (fun _ => D / 2) c wq L D sw b hc hw hprod
  calc _ ≤ |sw| * ∑ k, |(wq k : ℝ)| * (D / 2) := h
    _ = D / 2 * |sw| * ∑ k, |(wq k : ℝ)| := by rw [← sum_mul]; ring

/-- **KxK consumer.** Every tap's tile code is either a re-gridded producer code, with error at most
`D_k/2 + D_T/2 + 255·D_T/2^15` (`tap_err`), or a padding code, with error at most `D_T/2` (`pad_code`).
Both are at most `D_T·(1 + 255/2^15)` since `D_k ≤ D_T`. -/
theorem kxk_error {K : ℕ} (hK : K ≤ 65793) (x : Fin K → ℝ) (c wq : Fin K → ℤ) (L DT sw b : ℝ)
    (hc : ∀ k, 0 ≤ c k ∧ c k ≤ 255) (hw : ∀ k, -128 ≤ wq k ∧ wq k ≤ 127)
    (htap : ∀ k, |L + DT * c k - x k| ≤ DT + 255 * DT / 32768) :
    |sw * (DT * ((Wrap.accum 32 0 ((List.finRange K).map fun k => c k * wq k) : ℤ) : ℝ)) +
        (b + sw * L * ∑ k, (wq k : ℝ)) - (∑ k, x k * (sw * wq k) + b)|
      ≤ (DT + 255 * DT / 32768) * |sw| * ∑ k, |(wq k : ℝ)| := by
  have h := layer_error hK x (fun _ => DT + 255 * DT / 32768) c wq L DT sw b hc hw htap
  calc _ ≤ |sw| * ∑ k, |(wq k : ℝ)| * (DT + 255 * DT / 32768) := h
    _ = (DT + 255 * DT / 32768) * |sw| * ∑ k, |(wq k : ℝ)| := by rw [← sum_mul]; ring

/-- **Per-tap K×K consumers** (`taps = 1` in `q8_kernels.h`). Each receptive-field tap is its own split-K
segment, scaled by its own pixel's step, so `splitK_error` applies with error `D_k/2` per tap and no
re-grid. The conversion stores the bias with the floor terms of *all* taps, `b + Σ_t c t`, where
`c t = sw·L·colsum_t`. At run time the kernel subtracts the terms of the taps that fall in padding, which
hold `0` rather than the floor. The result is the split-K bias over the valid taps. -/
theorem pad_bias_split {ι : Type*} (T : Finset ι) (valid : ι → Prop) [DecidablePred valid] (c : ι → ℝ)
    (b : ℝ) :
    b + ∑ t ∈ T, c t - ∑ t ∈ T.filter (fun t => ¬ valid t), c t = b + ∑ t ∈ T.filter valid, c t := by
  rw [← sum_filter_add_sum_filter_not T valid c]
  ring

/-! ## 7. Approximate activation functions: a static accuracy licence -/

/-- **Absolute licence.** Every floor-pinned step satisfies `D ≥ -L/255` (`step_ge`). So if the kernel's
activation `s` is within `ε` of the true value `y` and is coded within half a step, the code is within
`D·(1/2 + 255·ε/|L|)` of `y` on *every* pixel. The dynamic per-pixel grid therefore gets a static accuracy
target. -/
theorem surrogate_licence (L D ε s y : ℝ) (U : ℤ) (hL : L < 0) (hD : -L / 255 ≤ D)
    (hsy : |s - y| ≤ ε) (hU : |L + D * U - s| ≤ D / 2) :
    |L + D * U - y| ≤ D * (1 / 2 + 255 * ε / (-L)) := by
  have hε : 0 ≤ ε := (abs_nonneg _).trans hsy
  have hD0 : 0 < D := lt_of_lt_of_le (by linarith) hD
  have key : ε ≤ D * (255 * ε / (-L)) := by
    have h1 : -L ≤ 255 * D := by linarith [(div_le_iff₀ (by norm_num : (0 : ℝ) < 255)).mp hD]
    rw [mul_div_assoc', le_div_iff₀ (by linarith)]
    nlinarith
  calc |L + D * U - y| = |(L + D * U - s) + (s - y)| := by ring_nf
    _ ≤ |L + D * U - s| + |s - y| := abs_add_le _ _
    _ ≤ D / 2 + ε := add_le_add hU hsy
    _ ≤ D / 2 + D * (255 * ε / (-L)) := by linarith
    _ = D * (1 / 2 + 255 * ε / (-L)) := by ring

/-- **Grid-relative licence.** If the kernel's activation `s` is within `e` of the true value `y` and the
pixel's grid holds `s` (`D = (max(m, 0) - L)/255` with `s ≤ m`), the code is within
`D·(1/2 + 255·e/(max(s, 0) - L))` of `y`. So the single number `sup 255·|s - y|/(max(s, 0) - L)` over all
fp32 inputs, which `gce2_check.c` computes exhaustively, bounds the activation's cost in code steps on
every pixel grid. Unlike `surrogate_licence`, large outputs are judged against their own (large) grids. -/
theorem surrogate_licence_grid (L m D e s y : ℝ) (U : ℤ) (hL : L < 0) (hD : D = (max m 0 - L) / 255)
    (hsm : s ≤ m) (hsy : |s - y| ≤ e) (hU : |L + D * U - s| ≤ D / 2) :
    |L + D * U - y| ≤ D * (1 / 2 + 255 * e / (max s 0 - L)) := by
  have he : 0 ≤ e := (abs_nonneg _).trans hsy
  have hs0 := le_max_right s 0
  have hpos : 0 < max s 0 - L := by linarith
  have hmm : max s 0 ≤ max m 0 := max_le_max hsm le_rfl
  have hge : max s 0 - L ≤ 255 * D := by rw [hD]; linarith
  have key : e ≤ D * (255 * e / (max s 0 - L)) := by
    rw [mul_div_assoc', le_div_iff₀ hpos]
    nlinarith [mul_le_mul_of_nonneg_left hge he]
  calc |L + D * U - y| = |(L + D * U - s) + (s - y)| := by ring_nf
    _ ≤ |L + D * U - s| + |s - y| := abs_add_le _ _
    _ ≤ D / 2 + e := add_le_add hU hsy
    _ ≤ D / 2 + D * (255 * e / (max s 0 - L)) := by linarith
    _ = D * (1 / 2 + 255 * e / (max s 0 - L)) := by ring

/-- **Relative licence.** Suppose the kernel's activation has relative error at most `δ`, that is
`|s - y| ≤ δ·|y|`. Then on the producer's own grid (`D = (max(m, 0) - L)/255` with `L ≤ y ≤ m`) its code is
within `D·(1/2 + 255·δ)` of the true value. In code steps, a relative error `δ` costs at most `255·δ`
steps everywhere. -/
theorem surrogate_licence_rel (L m D δ s y : ℝ) (U : ℤ) (hL : L < 0) (hD : D = (max m 0 - L) / 255)
    (hyL : L ≤ y) (hym : y ≤ m) (hδ : 0 ≤ δ) (hsy : |s - y| ≤ δ * |y|) (hU : |L + D * U - s| ≤ D / 2) :
    |L + D * U - y| ≤ D * (1 / 2 + 255 * δ) := by
  have hy : |y| ≤ 255 * D := by
    rw [hD, abs_le]
    have := le_max_left m 0
    have := le_max_right m 0
    constructor <;> nlinarith
  calc |L + D * U - y| = |(L + D * U - s) + (s - y)| := by ring_nf
    _ ≤ |L + D * U - s| + |s - y| := abs_add_le _ _
    _ ≤ D / 2 + δ * |y| := add_le_add hU hsy
    _ ≤ D / 2 + δ * (255 * D) := by nlinarith
    _ = D * (1 / 2 + 255 * δ) := by ring

/-- The per-tap hypothesis of `kxk_error` holds for re-gridded taps whose producer step is at most
the tile step. -/
theorem tap_err_tile (L x D DT : ℝ) (q M : ℕ) (hq : q ≤ 255) (hD : D ≤ DT) (hDT : 0 < DT)
    (hM : |(M : ℝ) - 32768 * D / DT| ≤ 1) (hprod : |L + D * q - x| ≤ D / 2) :
    |L + DT * (mulhrs q M : ℝ) - x| ≤ DT + 255 * DT / 32768 := by
  have := tap_err L x D DT q M hq hDT hM hprod
  linarith

/-! ## 8. Exact graph rewrite: a 1x1 conv commutes with nearest upsampling

`passes.commute_upsample_conv` rewrites `act(conv1x1(cat(up2 x, y)) + b)` into
`act(conv1x1(y; W_hi) + b + up2(conv1x1(x; W_lo)))`. The low-resolution product is computed at a quarter
of the pixels and read back at `(oh >> 1, ow >> 1)`. Feature maps here are functions from pixels to
channel vectors. -/

/-- Nearest 2x upsampling. Output pixel `(i, j)` copies input pixel `(i / 2, j / 2)`; this is the runtime's
`ih = oh·IH/OH` with `OH = 2·IH`, and the kernel's `oh >> 1`. -/
def up2 {α : Type*} (x : ℕ × ℕ → α) : ℕ × ℕ → α := fun p => x (p.1 / 2, p.2 / 2)

/-- Any pixelwise map commutes with nearest upsampling. This covers a 1x1 conv, which is a per-pixel linear
map, as well as the per-pixel dynamic quantizer (codes and step of a copied pixel are copies). So the
upsampled segment's codes at pixel `p` are exactly the low-resolution codes at `p / 2`. -/
theorem pixelwise_up2 {α β : Type*} (f : α → β) (x : ℕ × ℕ → α) :
    (fun p => f (up2 x p)) = up2 (fun p => f (x p)) := rfl

/-- A 1x1 conv at one pixel: output channel `o` is `Σ_c W o c · v c`. -/
def conv1 {ι κ : Type*} [Fintype ι] (W : κ → ι → ℝ) (v : ι → ℝ) : κ → ℝ := fun o => ∑ c, W o c * v c

/-- The channel sum over a concatenation `Fin.append a b` splits into its two parts: the weight columns of
`a` (`W_lo`) and those of `b` (`W_hi`). -/
theorem conv1_append {m n : ℕ} {κ : Type*} (W : κ → Fin (m + n) → ℝ) (a : Fin m → ℝ) (b : Fin n → ℝ)
    (o : κ) :
    conv1 W (Fin.append a b) o =
      conv1 (fun o c => W o (Fin.castAdd n c)) a o + conv1 (fun o c => W o (Fin.natAdd m c)) b o := by
  simp [conv1, Fin.sum_univ_add, Fin.append_left, Fin.append_right]

/-- The same split for the exact int32 accumulation of codes times int8 weights (no rounding anywhere): the
rewritten convolution is the split-K form of `splitK_error` with two segments, the low-resolution one read
at `p / 2` with that pixel's own step. -/
theorem accum_append {m n : ℕ} (a : Fin m → ℤ) (b : Fin n → ℤ) (wa : Fin m → ℤ) (wb : Fin n → ℤ) :
    ∑ c, Fin.append a b c * Fin.append wa wb c = ∑ c, a c * wa c + ∑ c, b c * wb c := by
  simp [Fin.sum_univ_add, Fin.append_left, Fin.append_right]

/-- **The rewrite is exact.** For every pixel `p` and output channel `o`, the conv over `cat(up2 x, y)` plus
bias equals the conv over `y` with `W_hi`, plus bias, plus the upsampled low-resolution product
`z = W_lo · x`. Applying the activation to both sides gives the fused `act(W_hi·y + b + up2 z)` that the
int8 conv computes with its pre-activation residual read at `(oh >> 1, ow >> 1)`. -/
theorem commute_upsample {m n : ℕ} {κ : Type*} (W : κ → Fin (m + n) → ℝ) (bias : κ → ℝ)
    (x : ℕ × ℕ → Fin m → ℝ) (y : ℕ × ℕ → Fin n → ℝ) (p : ℕ × ℕ) (o : κ) :
    conv1 W (Fin.append (up2 x p) (y p)) o + bias o =
      conv1 (fun o c => W o (Fin.natAdd m c)) (y p) o + bias o +
        up2 (fun q => conv1 (fun o c => W o (Fin.castAdd n c)) (x q)) p o := by
  rw [conv1_append]
  simp only [up2]
  ring

end QOnce
