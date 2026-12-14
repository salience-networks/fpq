import Mathlib
import Proofs.QOnce

/-!
# The deployed fp32 arithmetic

`QOnce` proves the FPQ arithmetic in exact real arithmetic; its integer parts (u8 × s8 products, wrapping int32
accumulation, the `vpmulhrsw` re-grid) are modelled bit-exactly there. The kernels evaluate everything else in
IEEE-754 binary32 with round-to-nearest-even:
* the dequantization epilogue (`fma(cvt(acc), fl(D·sw), b)`, or a chain of fmas for split-K),
* the output quantization of `q8_qo_flush` / `q8_qo_tile` / `q8_floor_quant_row`,
* the re-grid multipliers and the padding codes of the K×K consumers.

This file models each of those operations by the **standard model with an underflow term**: an operation whose
exact real result is `x` returns some `r` with `|r - x| ≤ u·|x| + η`. The runtime runs with flush-to-zero and
denormals-are-zero (`PT2N_MXCSR_FTZ_DAZ`, set by the caller thread and every worker), so binary32 round-to-nearest
satisfies the model with `u = 2^-24` and `η = 2^-126` (a result that would be subnormal is flushed to 0; without
FTZ, `η = 2^-150` and every theorem still holds). The hypotheses keep every magnitude far below the overflow
threshold `2^128`. An int32 → fp32 conversion of an integer is never subnormal: `|r - x| ≤ u·|x|`. DAZ reads a
subnormal operand as 0; no operand is subnormal: codes are integers, steps are at least `0.28/255`, and the
converter checks that no stored bias or weight scale is subnormal (`research/qnative/codegen.py`, `_fp_cert_bias`).
The activation is covered by its exhaustive certificate, run under the same MXCSR
(`research/kernels/gce_check.c ftz`, `research/results/gce_check_d3_ftz.txt`): `|y - silu z| ≤ 6.79·10^-5 = εa`
for every fp32 `z`, together with `y ≥ -0.278444`.

The correspondence between each kernel line and its hypothesis is by inspection (there is no C semantics in
Lean); the docstrings name the kernel functions.

Main results
* `silu_lipschitz`: `|silu a - silu b| ≤ (32/25)·|a - b|`.
* `quant_fp`: the deployed output quantization stores a step `D > 0` and codes `U` with
  `|L + D·U - y| ≤ D·(1/2 + 10^-4)`; its clamp never cuts, and `255·D ≥ -L·(1 - 10^-6)`.
* `dequant_fp`: the one-grid epilogue is within `((1+u)^3 - 1)·|D·sw·acc| + u·|b|` (plus underflow) of exact.
* `fma_chain`, `splitK_fp`: the same for split-K, `((1+u)^(n+2) - 1)` relative over `n` segments or taps.
* `multiplier_fp`, `pad_code_fp`: the fp32 re-grid multipliers satisfy `regrid_err`'s hypothesis, and the
  fp32 padding code encodes 0 within `D_T·(1/2 + 10^-4)`.
* `deployed_pointwise`, `deployed_kxk`, `deployed_splitK`: whole quantize-once layers as the kernel runs them, integer and fp32
  parts together.
-/

open Finset

namespace Fp32

open QOnce

/-! ## 0. Helpers for the rounding model -/

/-- An underflow term is absorbed into the relative error once the exact value is not tiny. -/
theorem absorb {r x u η v m : ℝ} (h : |r - x| ≤ u * |x| + η) (hm : m ≤ |x|) (hv : 0 ≤ v) (hη : η ≤ v * m) :
    |r - x| ≤ (u + v) * |x| := by
  have h1 : η ≤ v * |x| := hη.trans (mul_le_mul_of_nonneg_left hm hv)
  have e : (u + v) * |x| = u * |x| + v * |x| := add_mul u v |x|
  linarith

/-- A relative error bound as a multiplicative perturbation. -/
theorem rel_of {r x w : ℝ} (hx : x ≠ 0) (h : |r - x| ≤ w * |x|) : ∃ δ, |δ| ≤ w ∧ r = x * (1 + δ) := by
  refine ⟨(r - x) / x, ?_, ?_⟩
  · rw [abs_div, div_le_iff₀ (abs_pos.mpr hx)]
    exact h
  · field_simp
    ring

/-- Two relative perturbations compose. -/
theorem rel_mul {a b wa wb : ℝ} (ha : |a| ≤ wa) (hb : |b| ≤ wb) :
    |(1 + a) * (1 + b) - 1| ≤ wa + wb + wa * wb := by
  have e : (1 + a) * (1 + b) - 1 = a + b + a * b := by ring
  rw [e]
  have hab : |a * b| ≤ wa * wb := by
    rw [abs_mul]
    exact mul_le_mul ha hb (abs_nonneg _) ((abs_nonneg _).trans ha)
  calc |a + b + a * b| ≤ |a + b| + |a * b| := abs_add_le _ _
    _ ≤ |a| + |b| + |a * b| := by linarith [abs_add_le a b]
    _ ≤ wa + wb + wa * wb := by linarith

/-- Three relative perturbations of size at most `w ≤ 1/4` compose to at most `4·w`. -/
theorem rel_mul3 {a b c w : ℝ} (ha : |a| ≤ w) (hb : |b| ≤ w) (hc : |c| ≤ w) (hw : w ≤ 1 / 4) :
    |(1 + a) * (1 + b) * (1 + c) - 1| ≤ 4 * w := by
  have hw0 : 0 ≤ w := (abs_nonneg _).trans ha
  have h2 := rel_mul ha hb
  have e : (1 + a) * (1 + b) * (1 + c) = (1 + ((1 + a) * (1 + b) - 1)) * (1 + c) := by ring
  rw [e]
  have h3 := rel_mul h2 hc
  have : (w + w + w * w) + w + (w + w + w * w) * w ≤ 4 * w := by nlinarith
  linarith

/-! ## 1. SiLU is (32/25)-Lipschitz -/

theorem silu_hasDerivAt (z : ℝ) :
    HasDerivAt silu ((1 + Real.exp (-z) + z * Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2) z := by
  have hd : HasDerivAt (fun x => 1 + Real.exp (-x)) (-Real.exp (-z)) z := by
    have := ((hasDerivAt_neg z).exp).const_add 1
    simpa using this
  have hpos : (1 + Real.exp (-z)) ≠ 0 := by positivity
  have h := (hasDerivAt_id z).div hd hpos
  have e : silu = fun x => id x / (1 + Real.exp (-x)) := by
    funext x
    rfl
  rw [e]
  convert h using 1
  simp only [id]
  ring

theorem silu_deriv_le (z : ℝ) :
    ‖(1 + Real.exp (-z) + z * Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2‖ ≤ 32 / 25 := by
  set E := Real.exp (-z) with hE
  have hE0 : 0 < E := Real.exp_pos _
  have hden : 0 < (1 + E) ^ 2 := by positivity
  rw [Real.norm_eq_abs, abs_div, abs_of_pos hden, div_le_iff₀ hden]
  rw [abs_le]
  rcases le_or_gt 0 z with hz | hz
  · -- z ≥ 0: z·E = phi z·(1 + E) ≤ 0.28·(1 + E)
    have hphi := (phi_bounds z hz).2
    have hzE : z * E = phi z * (1 + E) := by
      unfold phi
      rw [hE, Real.exp_neg]
      have h1 : 0 < Real.exp z := Real.exp_pos z
      field_simp
      ring
    have hzE0 : 0 ≤ z * E := mul_nonneg hz hE0.le
    have h2 : z * E ≤ 28 / 100 * (1 + E) := by
      rw [hzE]
      exact mul_le_mul_of_nonneg_right hphi (by linarith)
    constructor <;> nlinarith
  · -- z < 0: -z ≤ E since 1 - z ≤ e^{-z}
    have h1 : -z + 1 ≤ E := by rw [hE]; exact Real.add_one_le_exp (-z)
    have h2 : z * E ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hz.le hE0.le
    have h3 : -(z * E) ≤ E * E := by nlinarith
    constructor <;> nlinarith

/-- **SiLU is Lipschitz** with constant `32/25`. -/
theorem silu_lipschitz (a b : ℝ) : |silu a - silu b| ≤ 32 / 25 * |a - b| := by
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (f := silu)
    (f' := fun z => (1 + Real.exp (-z) + z * Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2) (C := 32 / 25)
    (s := Set.univ) (fun z _ => (silu_hasDerivAt z).hasDerivWithinAt) (fun z _ => silu_deriv_le z)
    convex_univ (Set.mem_univ b) (Set.mem_univ a)
  simpa [Real.norm_eq_abs] using h

/-! ## 2. The deployed output quantization -/

/-- Binary32's `u ≤ 2^-24` and an underflow term `η` give one relative unit `6·10^-8` once the exact value is at
least `m` with `η ≤ 2^-80·m`. -/
theorem absorb6 {r x u η m : ℝ} (h : |r - x| ≤ u * |x| + η) (hm : m ≤ |x|) (hu : u ≤ 1 / 2 ^ 24)
    (hη : η ≤ 1 / 2 ^ 80 * m) : |r - x| ≤ 6 / 10 ^ 8 * |x| := by
  have h1 : η ≤ 1 / 2 ^ 80 * |x| := hη.trans (mul_le_mul_of_nonneg_left hm (by positivity))
  have h2 : u * |x| ≤ 1 / 2 ^ 24 * |x| := mul_le_mul_of_nonneg_right hu (abs_nonneg _)
  have h3 : (1 : ℝ) / 2 ^ 24 + 1 / 2 ^ 80 ≤ 6 / 10 ^ 8 := by norm_num
  have h4 : (1 / 2 ^ 24 + 1 / 2 ^ 80) * |x| ≤ 6 / 10 ^ 8 * |x| := mul_le_mul_of_nonneg_right h3 (abs_nonneg _)
  linarith [add_mul (1 / 2 ^ 24 : ℝ) (1 / 2 ^ 80) |x|]

/-- **Deployed output quantization.** `q8_qo_flush` (and `q8_qo_tile`, `q8_floor_quant_row`) computes, for a pixel
with maximum `M = max(0, max_c y_c)` and floor `L` (the fp32 constant `qo_floor`), in binary32: `rng = fl(M - L)`,
the compile-time constant `c255 = fl(1/255)`, the stored step `D = fl(rng·c255)`, `inv = fl(255/rng)`,
`off = fl(-L·inv)`; then per value `t = fma(y, inv, off)` (one rounding), `n = cvtps(t)` (round to nearest) and the
code `U = clamp8 n` (`packs` then `packus`). For every activation value `L ≤ y ≤ M`: the code is within
`D·(1/2 + 10^-4)` of `y`, so the clamp never cuts, and the stored step keeps `255·D ≥ -L·(1 - 10^-6)` (the fp32
form of `step_ge`). -/
theorem quant_fp (L M y u η rng c255 dd inv off t : ℝ) (n : ℤ)
    (hL1 : -1 ≤ L) (hL2 : L ≤ -1 / 4) (hM : 0 ≤ M) (hMb : M ≤ 2 ^ 40) (hy1 : L ≤ y) (hy2 : y ≤ M)
    (hu : u ≤ 1 / 2 ^ 24) (hη : η ≤ 1 / 2 ^ 126)
    (h1 : |rng - (M - L)| ≤ u * |M - L| + η)
    (h2 : |c255 - 1 / 255| ≤ u * |(1 : ℝ) / 255| + η)
    (h3 : |dd - rng * c255| ≤ u * |rng * c255| + η)
    (h4 : |inv - 255 / rng| ≤ u * |255 / rng| + η)
    (h5 : |off - -L * inv| ≤ u * |-L * inv| + η)
    (h6 : |t - (y * inv + off)| ≤ u * |y * inv + off| + η)
    (hn : |t - n| ≤ 1 / 2) :
    0 < dd ∧ -L * (1 - 1 / 10 ^ 6) ≤ 255 * dd ∧
      |L + dd * ((Q8.clamp8 n : ℤ) : ℝ) - y| ≤ dd * (1 / 2 + 1 / 10000) := by
  have hw : (6 : ℝ) / 10 ^ 8 ≤ 1 / 4 := by norm_num
  have hu' : u ≤ 6 / 10 ^ 8 := hu.trans (by norm_num)
  have hη' : η ≤ 1 / 2 ^ 126 := hη
  -- rng = (M - L)(1 + d1)
  have hR : (1 : ℝ) / 4 ≤ M - L := by linarith
  have hRpos : 0 < M - L := by linarith
  obtain ⟨d1, hd1, e1⟩ := rel_of hRpos.ne'
    (absorb6 h1 (m := 1 / 4) (by rw [abs_of_pos hRpos]; exact hR) hu (by norm_num at hη ⊢; linarith))
  -- c255 = (1/255)(1 + d2)
  obtain ⟨d2, hd2, e2⟩ := rel_of (by norm_num : (1 : ℝ) / 255 ≠ 0)
    (absorb6 h2 (m := 1 / 255) (by norm_num) hu (by norm_num at hη ⊢; linarith))
  have hd1' := abs_le.mp hd1
  have hd2' := abs_le.mp hd2
  have hrng : 0 < rng := by
    rw [e1]
    exact mul_pos hRpos (by linarith)
  have hrng1 : 1 / 4 * (1 - 6 / 10 ^ 8) ≤ rng := by
    rw [e1]
    exact mul_le_mul hR (by linarith) (by norm_num) hRpos.le
  have hrng2 : rng ≤ 2 ^ 41 := by
    rw [e1]
    calc (M - L) * (1 + d1) ≤ (2 ^ 40 + 1) * (1 + 6 / 10 ^ 8) :=
          mul_le_mul (by linarith) (by linarith) (by linarith) (by norm_num)
      _ ≤ 2 ^ 41 := by norm_num
  have hc255 : 1 / 255 * (1 - 6 / 10 ^ 8) ≤ c255 := by
    rw [e2]
    exact mul_le_mul_of_nonneg_left (by linarith) (by norm_num)
  have hc0 : 0 < c255 := lt_of_lt_of_le (by norm_num) hc255
  -- dd = rng·c255·(1 + d3)
  have hrc : 1 / 2000 ≤ |rng * c255| := by
    rw [abs_of_pos (mul_pos hrng hc0)]
    calc (1 : ℝ) / 2000 ≤ (1 / 4 * (1 - 6 / 10 ^ 8)) * (1 / 255 * (1 - 6 / 10 ^ 8)) := by norm_num
      _ ≤ rng * c255 := mul_le_mul hrng1 hc255 (by norm_num) hrng.le
  obtain ⟨d3, hd3, e3⟩ := rel_of (mul_pos hrng hc0).ne'
    (absorb6 h3 hrc hu (by norm_num at hη ⊢; linarith))
  -- inv = (255/rng)(1 + d4)
  have hir : 1 / 2 ^ 34 ≤ |255 / rng| := by
    rw [abs_of_pos (div_pos (by norm_num) hrng), le_div_iff₀ hrng]
    linarith
  obtain ⟨d4, hd4, e4⟩ := rel_of (div_pos (by norm_num) hrng).ne'
    (absorb6 h4 hir hu (by norm_num at hη ⊢; linarith))
  have hd3' := abs_le.mp hd3
  have hd4' := abs_le.mp hd4
  have hdd : 0 < dd := by
    rw [e3]
    exact mul_pos (mul_pos hrng hc0) (by linarith)
  have hinv : 0 < inv := by
    rw [e4]
    exact mul_pos (div_pos (by norm_num) hrng) (by linarith)
  -- the stored step times the reciprocal is (1 + d2)(1 + d3)(1 + d4), within 4·6e-8 of 1
  have hkey : dd * inv = (1 + d2) * (1 + d3) * (1 + d4) := by
    rw [e3, e4, e2]
    field_simp
  have hk0 : |dd * inv - 1| ≤ 4 * (6 / 10 ^ 8) := by
    rw [hkey]
    exact rel_mul3 hd2 hd3 hd4 hw
  have hk := abs_le.mp hk0
  -- 255·dd = (M - L)·P with P within 4·6e-8 of 1
  have hP : 255 * dd = (M - L) * ((1 + d1) * (1 + d2) * (1 + d3)) := by
    rw [e3, e2, e1]
    ring
  have hP' := abs_le.mp (rel_mul3 hd1 hd2 hd3 hw)
  have hML : (M - L) * (1 - 24 / 10 ^ 8) ≤ 255 * dd := by
    rw [hP]
    exact mul_le_mul_of_nonneg_left (by linarith) hRpos.le
  have hstep : -L * (1 - 1 / 10 ^ 6) ≤ 255 * dd := by
    have : -L * (1 - 1 / 10 ^ 6) ≤ (M - L) * (1 - 24 / 10 ^ 8) :=
      mul_le_mul (by linarith) (by norm_num) (by norm_num) hRpos.le
    linarith
  -- the code value: dd·t - (y - L) = (dd·inv - 1)(y - L) + dd·e5 + dd·e6
  have hE5 : |off - -L * inv| ≤ u * (-L * inv) + η := by
    have h := h5
    rwa [abs_of_pos (mul_pos (by linarith) hinv)] at h
  have hdi : dd * inv ≤ 1 + 24 / 10 ^ 8 := by linarith [hk.2]
  have hdi0 : 0 ≤ dd * inv := (mul_pos hdd hinv).le
  have hyL : 0 ≤ y - L := by linarith
  have hT1 : |(dd * inv - 1) * (y - L)| ≤ 24 / 10 ^ 8 * (M - L) := by
    rw [abs_mul, abs_of_nonneg hyL]
    exact mul_le_mul (by linarith) (by linarith) hyL (by norm_num)
  have hT2 : |dd * (off - -L * inv)| ≤ 6 / 10 ^ 8 * (1 + 24 / 10 ^ 8) * (M - L) + dd * (1 / 2 ^ 126) := by
    rw [abs_mul, abs_of_pos hdd]
    have a1 : dd * |off - -L * inv| ≤ dd * (u * (-L * inv) + η) := mul_le_mul_of_nonneg_left hE5 hdd.le
    have a2 : dd * (u * (-L * inv) + η) = u * -L * (dd * inv) + dd * η := by ring
    have a3 : u * -L ≤ 6 / 10 ^ 8 * (M - L) := mul_le_mul hu' (by linarith) (by linarith) (by norm_num)
    have a4 : u * -L * (dd * inv) ≤ 6 / 10 ^ 8 * (M - L) * (1 + 24 / 10 ^ 8) :=
      mul_le_mul a3 hdi hdi0 (by linarith)
    have a5 : dd * η ≤ dd * (1 / 2 ^ 126) := mul_le_mul_of_nonneg_left hη' hdd.le
    linarith
  have hT3 : |dd * (t - (y * inv + off))| ≤
      6 / 10 ^ 8 * ((1 + 24 / 10 ^ 8) * (M - L) + (6 / 10 ^ 8 * (1 + 24 / 10 ^ 8) * (M - L) + dd * (1 / 2 ^ 126)))
        + dd * (1 / 2 ^ 126) := by
    rw [abs_mul, abs_of_pos hdd]
    have b1 : |y * inv + off| ≤ (y - L) * inv + |off - -L * inv| := by
      have e : y * inv + off = (y - L) * inv + (off - -L * inv) := by ring
      rw [e]
      calc |(y - L) * inv + (off - -L * inv)| ≤ |(y - L) * inv| + |off - -L * inv| := abs_add_le _ _
        _ = (y - L) * inv + |off - -L * inv| := by rw [abs_of_nonneg (mul_nonneg hyL hinv.le)]
    have b2 : dd * |y * inv + off| ≤
        (1 + 24 / 10 ^ 8) * (M - L) + (6 / 10 ^ 8 * (1 + 24 / 10 ^ 8) * (M - L) + dd * (1 / 2 ^ 126)) := by
      have c1 : dd * |y * inv + off| ≤ dd * inv * (y - L) + dd * |off - -L * inv| := by
        have := mul_le_mul_of_nonneg_left b1 hdd.le
        linarith [mul_add dd ((y - L) * inv) |off - -L * inv|]
      have c2 : dd * inv * (y - L) ≤ (1 + 24 / 10 ^ 8) * (M - L) :=
        mul_le_mul hdi (by linarith) hyL (by norm_num)
      have c3 := hT2
      rw [abs_mul, abs_of_pos hdd] at c3
      linarith
    have b3 : dd * (u * |y * inv + off| + η) = u * (dd * |y * inv + off|) + dd * η := by ring
    have b4 : u * (dd * |y * inv + off|) ≤ 6 / 10 ^ 8 * (dd * |y * inv + off|) :=
      mul_le_mul_of_nonneg_right hu' (mul_nonneg hdd.le (abs_nonneg _))
    have b5 := mul_le_mul_of_nonneg_left b2 (by norm_num : (0 : ℝ) ≤ 6 / 10 ^ 8)
    have b6 : dd * η ≤ dd * (1 / 2 ^ 126) := mul_le_mul_of_nonneg_left hη' hdd.le
    have b7 : dd * |t - (y * inv + off)| ≤ dd * (u * |y * inv + off| + η) := mul_le_mul_of_nonneg_left h6 hdd.le
    linarith
  have hsplit : dd * t - (y - L) = (dd * inv - 1) * (y - L) + dd * (off - -L * inv) + dd * (t - (y * inv + off)) := by
    ring
  have hcode : |dd * t - (y - L)| ≤ dd * (1 / 10000) := by
    rw [hsplit]
    have := abs_add_le ((dd * inv - 1) * (y - L) + dd * (off - -L * inv)) (dd * (t - (y * inv + off)))
    have := abs_add_le ((dd * inv - 1) * (y - L)) (dd * (off - -L * inv))
    linarith
  -- the clamp never cuts
  rw [abs_le] at hn hcode
  have ht0 : -(1 / 10000) ≤ t := by
    by_contra hc
    have := mul_lt_mul_of_pos_left (not_le.mp hc) hdd
    linarith [hcode.1]
  have ht1 : t ≤ 2551 / 10 := by
    by_contra hc
    have := mul_lt_mul_of_pos_left (not_le.mp hc) hdd
    linarith [hcode.2]
  have hn0 : (0 : ℤ) ≤ n := by
    have : (-1 : ℝ) < n := by linarith
    have : (-1 : ℤ) < n := by exact_mod_cast this
    omega
  have hn1 : n ≤ 255 := by
    have : (n : ℝ) < 256 := by linarith
    have : n < 256 := by exact_mod_cast this
    omega
  have hcl : Q8.clamp8 n = n := by
    unfold Q8.clamp8
    rw [min_eq_right hn1, max_eq_right hn0]
  refine ⟨hdd, hstep, ?_⟩
  have f1 := mul_le_mul_of_nonneg_left hn.2 hdd.le
  have f2 := mul_le_mul_of_nonneg_left hn.1 hdd.le
  rw [hcl, abs_le]
  constructor <;> linarith [hcode.1, hcode.2]

/-! ## 3. The dequantization epilogues -/

/-- **One-grid epilogue** (1×1 and K×K consumers, `q8_pw_body` and `q8_conv_body`): `a = cvt(acc)` (an integer,
never subnormal), `s = fl(D·sw)` and `z = fma(a, s, b)` (one rounding). The result is within
`((1+u)^3 - 1)·|D·sw·acc| + u·|b|`, plus underflow terms, of the exact real epilogue `D·sw·acc + b`. -/
theorem dequant_fp (acc D sw b u η a s z : ℝ) (hu : 0 ≤ u)
    (ha : |a - acc| ≤ u * |acc|) (hs : |s - D * sw| ≤ u * |D * sw| + η)
    (hz : |z - (a * s + b)| ≤ u * |a * s + b| + η) :
    |z - (D * sw * acc + b)| ≤
      ((1 + u) ^ 3 - 1) * |D * sw * acc| + u * |b| + ((1 + u) ^ 2 * |acc| + 1) * η := by
  have hP : |D * sw * acc| = |D * sw| * |acc| := abs_mul _ _
  have e : a * s - D * sw * acc = acc * (s - D * sw) + (a - acc) * (D * sw) + (a - acc) * (s - D * sw) := by
    ring
  have i1 : |acc * (s - D * sw)| ≤ |acc| * (u * |D * sw| + η) := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left hs (abs_nonneg _)
  have i2 : |(a - acc) * (D * sw)| ≤ u * |acc| * |D * sw| := by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right ha (abs_nonneg _)
  have i3 : |(a - acc) * (s - D * sw)| ≤ u * |acc| * (u * |D * sw| + η) := by
    rw [abs_mul]
    exact mul_le_mul ha hs (abs_nonneg _) (mul_nonneg hu (abs_nonneg _))
  have hX : |a * s - D * sw * acc| ≤
      |acc| * (u * |D * sw| + η) + u * |acc| * |D * sw| + u * |acc| * (u * |D * sw| + η) := by
    rw [e]
    have := abs_add_le (acc * (s - D * sw) + (a - acc) * (D * sw)) ((a - acc) * (s - D * sw))
    have := abs_add_le (acc * (s - D * sw)) ((a - acc) * (D * sw))
    linarith
  have has : |a * s + b| ≤ |D * sw * acc| + |a * s - D * sw * acc| + |b| := by
    have e2 : a * s + b = D * sw * acc + (a * s - D * sw * acc) + b := by ring
    rw [e2]
    have := abs_add_le (D * sw * acc + (a * s - D * sw * acc)) b
    have := abs_add_le (D * sw * acc) (a * s - D * sw * acc)
    linarith
  have hu1 := mul_le_mul_of_nonneg_left has hu
  have hu2 := mul_le_mul_of_nonneg_left hX hu
  have ez : z - (D * sw * acc + b) = (a * s - D * sw * acc) + (z - (a * s + b)) := by ring
  rw [ez]
  have := abs_add_le (a * s - D * sw * acc) (z - (a * s + b))
  rw [hP] at hu1 ⊢
  linarith

/-- **Split-K epilogue** (segments of a concatenated input, or receptive-field taps): `f 0 = 0` and
`f (s+1) = fma(cvt(acc s), D s, f s)`. After `n` steps `f n` is within
`((1+u)^(n+1) - 1)·Σ|acc s·D s| + n·(1+u)^n·η` of the exact `Σ acc s·D s`. -/
theorem fma_chain (u η : ℝ) (hu : 0 ≤ u) (hη : 0 ≤ η) (acc a D f : ℕ → ℝ) (hf0 : f 0 = 0) (n : ℕ)
    (ha : ∀ s < n, |a s - acc s| ≤ u * |acc s|)
    (hf : ∀ s < n, |f (s + 1) - (a s * D s + f s)| ≤ u * |a s * D s + f s| + η) :
    |f n - ∑ s ∈ range n, acc s * D s| ≤
      ((1 + u) ^ (n + 1) - 1) * ∑ s ∈ range n, |acc s * D s| + n * (1 + u) ^ n * η := by
  induction n with
  | zero => simp [hf0]
  | succ n ih =>
    have ih := ih (fun s hs => ha s (by omega)) (fun s hs => hf s (by omega))
    rw [sum_range_succ, sum_range_succ]
    have hS : |∑ s ∈ range n, acc s * D s| ≤ ∑ s ∈ range n, |acc s * D s| := abs_sum_le_sum_abs _ _
    have hat : |a n * D n - acc n * D n| ≤ u * |acc n * D n| := by
      have e : a n * D n - acc n * D n = (a n - acc n) * D n := by ring
      rw [e, abs_mul, abs_mul, ← mul_assoc]
      exact mul_le_mul_of_nonneg_right (ha n (by omega)) (abs_nonneg _)
    have hfn : |f n| ≤ ∑ s ∈ range n, |acc s * D s| + |f n - ∑ s ∈ range n, acc s * D s| := by
      have := abs_add_le (∑ s ∈ range n, acc s * D s) (f n - ∑ s ∈ range n, acc s * D s)
      rw [add_sub_cancel] at this
      linarith
    have hadn : |a n * D n| ≤ |acc n * D n| + u * |acc n * D n| := by
      have := abs_add_le (acc n * D n) (a n * D n - acc n * D n)
      rw [add_sub_cancel] at this
      linarith
    have hsum : |a n * D n + f n| ≤ |a n * D n| + |f n| := abs_add_le _ _
    have hstep : |f (n + 1) - (∑ s ∈ range n, acc s * D s + acc n * D n)| ≤
        |f (n + 1) - (a n * D n + f n)| + |a n * D n - acc n * D n| +
          |f n - ∑ s ∈ range n, acc s * D s| := by
      have e : f (n + 1) - (∑ s ∈ range n, acc s * D s + acc n * D n) =
          (f (n + 1) - (a n * D n + f n)) + (a n * D n - acc n * D n) +
            (f n - ∑ s ∈ range n, acc s * D s) := by ring
      rw [e]
      have := abs_add_le ((f (n + 1) - (a n * D n + f n)) + (a n * D n - acc n * D n))
        (f n - ∑ s ∈ range n, acc s * D s)
      have := abs_add_le (f (n + 1) - (a n * D n + f n)) (a n * D n - acc n * D n)
      linarith
    have hP1 : 1 ≤ (1 + u) ^ n := one_le_pow₀ (by linarith)
    have hS0 : 0 ≤ ∑ s ∈ range n, |acc s * D s| := sum_nonneg (fun _ _ => abs_nonneg _)
    have k1 := mul_le_mul_of_nonneg_left (hsum.trans (add_le_add hadn hfn)) hu
    have k2 := mul_le_mul_of_nonneg_left ih hu
    have k3 : 0 ≤ (1 + u) ^ 2 * ((1 + u) ^ n - 1) * |acc n * D n| :=
      mul_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) (abs_nonneg _)
    have k4 : 0 ≤ ((1 + u) * (1 + u) ^ n - 1) * η := by
      have : (1 : ℝ) * (1 + u) ^ n ≤ (1 + u) * (1 + u) ^ n :=
        mul_le_mul_of_nonneg_right (by linarith) (by linarith)
      exact mul_nonneg (by linarith) hη
    have hfs := hf n (by omega)
    have q1 : (1 + u) ^ (n + 1) = (1 + u) ^ n * (1 + u) := pow_succ _ _
    have q2 : (1 + u) ^ (n + 1 + 1) = (1 + u) ^ n * (1 + u) * (1 + u) := by rw [pow_succ, pow_succ]
    rw [q1] at ih k2
    rw [q2, q1]
    push_cast
    linarith

/-- The split-K epilogue's last step `z = fma(f n, sw, b)`: the whole split-K epilogue is within
`((1+u)^(n+2) - 1)·|sw|·Σ|acc s·D s| + u·|b|`, plus underflow terms, of the exact `sw·Σ acc s·D s + b`. -/
theorem splitK_fp (u η : ℝ) (hu : 0 ≤ u) (hη : 0 ≤ η) (acc a D f : ℕ → ℝ) (hf0 : f 0 = 0) (n : ℕ)
    (ha : ∀ s < n, |a s - acc s| ≤ u * |acc s|)
    (hf : ∀ s < n, |f (s + 1) - (a s * D s + f s)| ≤ u * |a s * D s + f s| + η) (sw b z : ℝ)
    (hz : |z - (f n * sw + b)| ≤ u * |f n * sw + b| + η) :
    |z - (sw * ∑ s ∈ range n, acc s * D s + b)| ≤
      ((1 + u) ^ (n + 2) - 1) * (|sw| * ∑ s ∈ range n, |acc s * D s|) + u * |b| +
        (n * (1 + u) ^ (n + 1) * |sw| + 1) * η := by
  have hc := fma_chain u η hu hη acc a D f hf0 n ha hf
  have hS : |∑ s ∈ range n, acc s * D s| ≤ ∑ s ∈ range n, |acc s * D s| := abs_sum_le_sum_abs _ _
  have hfn : |f n| ≤ ∑ s ∈ range n, |acc s * D s| + |f n - ∑ s ∈ range n, acc s * D s| := by
    have := abs_add_le (∑ s ∈ range n, acc s * D s) (f n - ∑ s ∈ range n, acc s * D s)
    rw [add_sub_cancel] at this
    linarith
  have e : z - (sw * ∑ s ∈ range n, acc s * D s + b) =
      (z - (f n * sw + b)) + sw * (f n - ∑ s ∈ range n, acc s * D s) := by ring
  rw [e]
  have i1 := abs_add_le (z - (f n * sw + b)) (sw * (f n - ∑ s ∈ range n, acc s * D s))
  have i2 : |sw * (f n - ∑ s ∈ range n, acc s * D s)| = |sw| * |f n - ∑ s ∈ range n, acc s * D s| :=
    abs_mul _ _
  have i3 : |f n * sw + b| ≤ |f n| * |sw| + |b| := by
    have := abs_add_le (f n * sw) b
    rw [abs_mul] at this
    linarith
  have i4 := mul_le_mul_of_nonneg_left i3 hu
  have i5 := mul_le_mul_of_nonneg_right hfn (abs_nonneg sw)
  have i6 := mul_le_mul_of_nonneg_left i5 hu
  have i7 := mul_le_mul_of_nonneg_left hc (abs_nonneg sw)
  have i8 := mul_le_mul_of_nonneg_left i7 hu
  have q1 : (1 + u) ^ (n + 2) = (1 + u) ^ n * (1 + u) * (1 + u) := by rw [pow_succ, pow_succ]
  have q2 : (1 + u) ^ (n + 1) = (1 + u) ^ n * (1 + u) := pow_succ _ _
  rw [q2] at i7 i8
  rw [q1, q2]
  linarith

/-! ## 4. The K×K consumer's fp32 setup -/

/-- **Re-grid multiplier in fp32.** The K×K setup computes `k15 = fl(fl(1/D_T)·2^15)` and, per producer step
`D ≤ D_T`, `M = min(cvtps(fl(D·k15)), 2^15 - 1)`. The roundings move `D·k15` by less than `0.01` from `2^15·D/D_T`,
so `M` satisfies `regrid_err`'s hypothesis `|M - 2^15·D/D_T| ≤ 1`. -/
theorem multiplier_fp (D DT u η i k t : ℝ) (r : ℤ) (hD : 1 / 2 ^ 12 ≤ D) (hDT : D ≤ DT) (hDTb : DT ≤ 2 ^ 40)
    (hu : u ≤ 1 / 2 ^ 24) (hη : η ≤ 1 / 2 ^ 126)
    (hi : |i - 1 / DT| ≤ u * |1 / DT| + η) (hk : |k - i * 32768| ≤ u * |i * 32768| + η)
    (ht : |t - D * k| ≤ u * |D * k| + η) (hr : |t - r| ≤ 1 / 2) :
    0 ≤ min 32767 r ∧ min 32767 r ≤ 32767 ∧ |((min 32767 r : ℤ) : ℝ) - 32768 * D / DT| ≤ 1 := by
  have hw : (6 : ℝ) / 10 ^ 8 ≤ 1 / 4 := by norm_num
  have hD0 : 0 < D := lt_of_lt_of_le (by norm_num) hD
  have hDT0 : 0 < DT := lt_of_lt_of_le hD0 hDT
  have hiDT : 1 / 2 ^ 40 ≤ |1 / DT| := by
    rw [abs_of_pos (one_div_pos.mpr hDT0)]
    exact one_div_le_one_div_of_le hDT0 hDTb
  obtain ⟨d1, hd1, e1⟩ := rel_of (one_div_pos.mpr hDT0).ne'
    (absorb6 hi hiDT hu (by norm_num at hη ⊢; linarith))
  have hd1' := abs_le.mp hd1
  have hi1 : 1 / 2 ^ 40 * (1 - 6 / 10 ^ 8) ≤ i := by
    rw [e1]
    exact mul_le_mul (one_div_le_one_div_of_le hDT0 hDTb) (by linarith) (by norm_num) (one_div_pos.mpr hDT0).le
  have hi0 : 0 < i := lt_of_lt_of_le (by norm_num) hi1
  have hik : 1 / 2 ^ 40 ≤ |i * 32768| := by
    rw [abs_of_pos (mul_pos hi0 (by norm_num))]
    linarith
  obtain ⟨d2, hd2, e2⟩ := rel_of (mul_pos hi0 (by norm_num)).ne'
    (absorb6 hk hik hu (by norm_num at hη ⊢; linarith))
  have hd2' := abs_le.mp hd2
  have hk1 : 1 / 2 ^ 26 ≤ k := by
    rw [e2]
    have h1 : 1 / 2 ^ 40 * (1 - 6 / 10 ^ 8) * 32768 ≤ i * 32768 := mul_le_mul_of_nonneg_right hi1 (by norm_num)
    have h2 : 1 / 2 ^ 40 * (1 - 6 / 10 ^ 8) * 32768 * (1 - 6 / 10 ^ 8) ≤ i * 32768 * (1 + d2) :=
      mul_le_mul h1 (by linarith) (by norm_num) (mul_pos hi0 (by norm_num)).le
    have h3 : (1 : ℝ) / 2 ^ 26 ≤ 1 / 2 ^ 40 * (1 - 6 / 10 ^ 8) * 32768 * (1 - 6 / 10 ^ 8) := by norm_num
    linarith
  have hk0 : 0 < k := lt_of_lt_of_le (by norm_num) hk1
  have hDk : 1 / 2 ^ 38 ≤ |D * k| := by
    rw [abs_of_pos (mul_pos hD0 hk0)]
    calc (1 : ℝ) / 2 ^ 38 = 1 / 2 ^ 12 * (1 / 2 ^ 26) := by norm_num
      _ ≤ D * k := mul_le_mul hD hk1 (by norm_num) hD0.le
  obtain ⟨d3, hd3, e3⟩ := rel_of (mul_pos hD0 hk0).ne'
    (absorb6 ht hDk hu (by norm_num at hη ⊢; linarith))
  have ht' : t = 32768 * D / DT * ((1 + d1) * (1 + d2) * (1 + d3)) := by
    rw [e3, e2, e1]
    field_simp
  have hP := abs_le.mp (rel_mul3 hd1 hd2 hd3 hw)
  have hx0 : 0 < 32768 * D / DT := div_pos (by positivity) hDT0
  have hx1 : 32768 * D / DT ≤ 32768 := by
    rw [div_le_iff₀ hDT0]
    linarith
  have htx : |t - 32768 * D / DT| ≤ 1 / 100 := by
    rw [ht']
    have e : 32768 * D / DT * ((1 + d1) * (1 + d2) * (1 + d3)) - 32768 * D / DT =
        32768 * D / DT * ((1 + d1) * (1 + d2) * (1 + d3) - 1) := by ring
    rw [e, abs_mul, abs_of_pos hx0]
    calc 32768 * D / DT * |(1 + d1) * (1 + d2) * (1 + d3) - 1| ≤ 32768 * (4 * (6 / 10 ^ 8)) :=
          mul_le_mul hx1 (rel_mul3 hd1 hd2 hd3 hw) (abs_nonneg _) (by norm_num)
      _ ≤ 1 / 100 := by norm_num
  rw [abs_le] at hr htx
  have hr0 : (0 : ℤ) ≤ r := by
    have h : (-1 : ℝ) < r := by linarith
    have : (-1 : ℤ) < r := by exact_mod_cast h
    omega
  refine ⟨le_min (by norm_num) hr0, min_le_left _ _, ?_⟩
  rcases le_or_gt r 32767 with h | h
  · rw [min_eq_right h]
    exact abs_le.mpr ⟨by linarith, by linarith⟩
  · rw [min_eq_left h.le]
    have : (32768 : ℝ) ≤ r := by exact_mod_cast (show (32768 : ℤ) ≤ r by omega)
    push_cast
    exact abs_le.mpr ⟨by linarith, by linarith⟩

/-- **Padding code in fp32.** A border tile computes `inv = fl(1/D_T)` and the padding code
`clamp8(lrintf(fl(-L·inv)))`. With the fp32 step bound `255·D_T ≥ -L·(1 - 10^-6)` (`quant_fp`, inherited by the
maximum `D_T` of the producer steps), the clamp never cuts and the code encodes `0` within `D_T·(1/2 + 10^-4)`. -/
theorem pad_code_fp (L DT u η i p : ℝ) (n : ℤ) (hL2 : L ≤ -1 / 4)
    (hDT : -L * (1 - 1 / 10 ^ 6) ≤ 255 * DT) (hDTb : DT ≤ 2 ^ 40) (hu : u ≤ 1 / 2 ^ 24) (hη : η ≤ 1 / 2 ^ 126)
    (hi : |i - 1 / DT| ≤ u * |1 / DT| + η) (hp : |p - -L * i| ≤ u * |-L * i| + η) (hn : |p - n| ≤ 1 / 2) :
    0 ≤ Q8.clamp8 n ∧ Q8.clamp8 n ≤ 255 ∧ |L + DT * ((Q8.clamp8 n : ℤ) : ℝ)| ≤ DT * (1 / 2 + 1 / 10000) := by
  have hw : (6 : ℝ) / 10 ^ 8 ≤ 1 / 4 := by norm_num
  have hDT0 : 0 < DT := by linarith
  have hiDT : 1 / 2 ^ 40 ≤ |1 / DT| := by
    rw [abs_of_pos (one_div_pos.mpr hDT0)]
    exact one_div_le_one_div_of_le hDT0 hDTb
  obtain ⟨d1, hd1, e1⟩ := rel_of (one_div_pos.mpr hDT0).ne'
    (absorb6 hi hiDT hu (by norm_num at hη ⊢; linarith))
  have hd1' := abs_le.mp hd1
  have hi1 : 1 / 2 ^ 40 * (1 - 6 / 10 ^ 8) ≤ i := by
    rw [e1]
    exact mul_le_mul (one_div_le_one_div_of_le hDT0 hDTb) (by linarith) (by norm_num) (one_div_pos.mpr hDT0).le
  have hi0 : 0 < i := lt_of_lt_of_le (by norm_num) hi1
  have hLi : 1 / 2 ^ 43 ≤ |-L * i| := by
    rw [abs_of_pos (mul_pos (by linarith) hi0)]
    calc (1 : ℝ) / 2 ^ 43 ≤ 1 / 4 * (1 / 2 ^ 40 * (1 - 6 / 10 ^ 8)) := by norm_num
      _ ≤ -L * i := mul_le_mul (by linarith) hi1 (by norm_num) (by linarith)
  obtain ⟨d2, hd2, e2⟩ := rel_of (mul_pos (by linarith) hi0).ne'
    (absorb6 hp hLi hu (by norm_num at hη ⊢; linarith))
  have hpDT : p * DT = -L * ((1 + d1) * (1 + d2)) := by
    rw [e2, e1]
    field_simp
  have hQ := abs_le.mp (rel_mul hd1 hd2)
  have hQ' : |(1 + d1) * (1 + d2) - 1| ≤ 13 / 10 ^ 8 := by
    have := rel_mul hd1 hd2
    have h2 : (6 : ℝ) / 10 ^ 8 + 6 / 10 ^ 8 + 6 / 10 ^ 8 * (6 / 10 ^ 8) ≤ 13 / 10 ^ 8 := by norm_num
    linarith
  have hQ2 := abs_le.mp hQ'
  -- p·DT is within 13e-8 relative of -L
  have hlo : -L * (1 - 13 / 10 ^ 8) ≤ p * DT := by
    rw [hpDT]
    exact mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  have hhi : p * DT ≤ -L * (1 + 13 / 10 ^ 8) := by
    rw [hpDT]
    exact mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  rw [abs_le] at hn
  have hp0 : 0 < p := by
    by_contra hc
    have := mul_le_mul_of_nonneg_right (not_lt.mp hc) hDT0.le
    nlinarith
  have hp1 : p ≤ 2551 / 10 := by
    by_contra hc
    have := mul_lt_mul_of_pos_right (not_le.mp hc) hDT0
    nlinarith
  have hn0 : (0 : ℤ) ≤ n := by
    have h : (-1 : ℝ) < n := by linarith
    have : (-1 : ℤ) < n := by exact_mod_cast h
    omega
  have hn1 : n ≤ 255 := by
    have h : (n : ℝ) < 256 := by linarith
    have : n < 256 := by exact_mod_cast h
    omega
  have hcl : Q8.clamp8 n = n := by
    unfold Q8.clamp8
    rw [min_eq_right hn1, max_eq_right hn0]
  refine ⟨by rw [hcl]; exact hn0, by rw [hcl]; exact hn1, ?_⟩
  rw [hcl]
  have f1 := mul_le_mul_of_nonneg_left hn.2 hDT0.le
  have f2 := mul_le_mul_of_nonneg_left hn.1 hDT0.le
  -- -L·13e-8 ≤ DT·255·13e-8/(1 - 1e-6) ≤ DT·10^-4·(1/3)
  have f3 : -L * (13 / 10 ^ 8) ≤ DT * (1 / 10000) := by nlinarith
  rw [abs_le]
  constructor <;> nlinarith

/-- One re-gridded tap of a K×K consumer, with the fp32 producer bound of `quant_fp`. -/
theorem tap_err_fp (L x D DT : ℝ) (q M : ℕ) (hq : q ≤ 255) (hD : D ≤ DT) (hDT : 0 < DT)
    (hM : |(M : ℝ) - 32768 * D / DT| ≤ 1) (hprod : |L + D * q - x| ≤ D * (1 / 2 + 1 / 10000)) :
    |L + DT * (mulhrs q M : ℝ) - x| ≤ DT * (1 + 1 / 10000 + 255 / 32768) := by
  have h := regrid_err q M D DT hq hDT hM
  have h2 : D * (1 / 2 + 1 / 10000) ≤ DT * (1 / 2 + 1 / 10000) := mul_le_mul_of_nonneg_right hD (by norm_num)
  have e : L + DT * (mulhrs q M : ℝ) - x = (DT * (mulhrs q M : ℝ) - D * q) + (L + D * q - x) := by ring
  rw [e]
  have := abs_add_le (DT * (mulhrs q M : ℝ) - D * q) (L + D * q - x)
  linarith

/-! ## 5. Whole layers as deployed -/

/-- **Composition.** If the stored code is within `εq` of the fp32 activation output `y`, `y` is within `εa` of
`silu z` (the activation certificate), the fp32 pre-activation `z` is within `F` of the exact real epilogue `zr`,
and `zr` is within `B` of the ideal pre-activation `z*`, then the code is within `εq + εa + (32/25)·(B + F)` of
`silu z*`. -/
theorem deployed_compose (zs zr z y Lo dd U εq εa B F : ℝ) (hq : |Lo + dd * U - y| ≤ εq)
    (hy : |y - silu z| ≤ εa) (hfp : |z - zr| ≤ F) (hreal : |zr - zs| ≤ B) :
    |Lo + dd * U - silu zs| ≤ εq + εa + 32 / 25 * (B + F) := by
  have hl := silu_lipschitz z zs
  have h1 : |z - zs| ≤ F + B := by
    have e : z - zs = (z - zr) + (zr - zs) := by ring
    rw [e]
    exact (abs_add_le _ _).trans (add_le_add hfp hreal)
  have e : Lo + dd * U - silu zs = (Lo + dd * U - y) + (y - silu z) + (silu z - silu zs) := by ring
  rw [e]
  have := abs_add_le ((Lo + dd * U - y) + (y - silu z)) (silu z - silu zs)
  have := abs_add_le (Lo + dd * U - y) (y - silu z)
  linarith

/-- **A quantize-once 1×1 layer as deployed** (`q8_pw_body`, one producer segment). Integer part: `K ≤ 65793`
u8 codes `c` of one producer pixel (floor `Lin`, stored step `D`, code `k` within `e k` of the real input `x k`)
times s8 weights `wq`, accumulated with int32 wraparound into `acc`. Fp32 part: `a = cvt(acc)`, `s = fl(D·sw)`,
`z = fma(a, s, bs)` with the stored converted bias `bs` (within `εb` of `b + sw·Lin·Σ wq`), the activation `y`
(its certificate: `|y - silu z| ≤ εa`) and the output code `U` on the output grid `(Lo, dd)` (`quant_fp`:
`|Lo + dd·U - y| ≤ dd·(1/2 + 10^-4)`). Then the output code represents `silu(Σ x k·(sw·wq k) + b)`, the layer
evaluated in exact real arithmetic on its real inputs, within the bound below. -/
theorem deployed_pointwise {K : ℕ} (hK : K ≤ 65793) (x e : Fin K → ℝ) (c wq : Fin K → ℤ) (acc : ℤ)
    (hacc : acc = Wrap.accum 32 0 ((List.finRange K).map fun k => c k * wq k)) (Lin D sw b bs εb : ℝ)
    (hc : ∀ k, 0 ≤ c k ∧ c k ≤ 255) (hw : ∀ k, -128 ≤ wq k ∧ wq k ≤ 127)
    (herr : ∀ k, |Lin + D * c k - x k| ≤ e k) (hb : |bs - (b + sw * Lin * ∑ k, (wq k : ℝ))| ≤ εb)
    (u η a s z y εa Lo dd U : ℝ) (hu : 0 ≤ u)
    (ha : |a - acc| ≤ u * |(acc : ℝ)|) (hs : |s - D * sw| ≤ u * |D * sw| + η)
    (hz : |z - (a * s + bs)| ≤ u * |a * s + bs| + η)
    (hy : |y - silu z| ≤ εa) (hq : |Lo + dd * U - y| ≤ dd * (1 / 2 + 1 / 10000)) :
    |Lo + dd * U - silu (∑ k, x k * (sw * wq k) + b)| ≤
      dd * (1 / 2 + 1 / 10000) + εa + 32 / 25 * ((|sw| * ∑ k, |(wq k : ℝ)| * e k + εb) +
        (((1 + u) ^ 3 - 1) * |D * sw * acc| + u * |bs| + ((1 + u) ^ 2 * |(acc : ℝ)| + 1) * η)) := by
  have hfp := dequant_fp (acc : ℝ) D sw bs u η a s z hu ha hs hz
  have hlay := layer_error hK x e c wq Lin D sw b hc hw herr
  rw [← hacc] at hlay
  have hreal : |D * sw * acc + bs - (∑ k, x k * (sw * wq k) + b)| ≤ |sw| * ∑ k, |(wq k : ℝ)| * e k + εb := by
    have e1 : D * sw * acc + bs - (∑ k, x k * (sw * wq k) + b) =
        (sw * (D * acc) + (b + sw * Lin * ∑ k, (wq k : ℝ)) - (∑ k, x k * (sw * wq k) + b)) +
          (bs - (b + sw * Lin * ∑ k, (wq k : ℝ))) := by ring
    rw [e1]
    exact (abs_add_le _ _).trans (add_le_add hlay hb)
  exact deployed_compose _ _ z y Lo dd U _ εa _ _ hq hy hfp hreal

/-- **A quantize-once K×K layer as deployed.** Every tile code is within `D_T·(1 + 10^-4 + 255/2^15)` of its real
input: re-gridded taps by `tap_err_fp` (with `multiplier_fp` for the fp32 multipliers), padding taps by
`pad_code_fp`. The epilogue is the one-grid `dequant_fp` with the tile step `D_T`. -/
theorem deployed_kxk {K : ℕ} (hK : K ≤ 65793) (x : Fin K → ℝ) (c wq : Fin K → ℤ) (acc : ℤ)
    (hacc : acc = Wrap.accum 32 0 ((List.finRange K).map fun k => c k * wq k)) (Lin DT sw b bs εb : ℝ)
    (hc : ∀ k, 0 ≤ c k ∧ c k ≤ 255) (hw : ∀ k, -128 ≤ wq k ∧ wq k ≤ 127)
    (htap : ∀ k, |Lin + DT * c k - x k| ≤ DT * (1 + 1 / 10000 + 255 / 32768))
    (hb : |bs - (b + sw * Lin * ∑ k, (wq k : ℝ))| ≤ εb)
    (u η a s z y εa Lo dd U : ℝ) (hu : 0 ≤ u)
    (ha : |a - acc| ≤ u * |(acc : ℝ)|) (hs : |s - DT * sw| ≤ u * |DT * sw| + η)
    (hz : |z - (a * s + bs)| ≤ u * |a * s + bs| + η)
    (hy : |y - silu z| ≤ εa) (hq : |Lo + dd * U - y| ≤ dd * (1 / 2 + 1 / 10000)) :
    |Lo + dd * U - silu (∑ k, x k * (sw * wq k) + b)| ≤
      dd * (1 / 2 + 1 / 10000) + εa + 32 / 25 * ((DT * (1 + 1 / 10000 + 255 / 32768) * |sw| *
        ∑ k, |(wq k : ℝ)| + εb) +
        (((1 + u) ^ 3 - 1) * |DT * sw * acc| + u * |bs| + ((1 + u) ^ 2 * |(acc : ℝ)| + 1) * η)) := by
  have h := deployed_pointwise hK x (fun _ => DT * (1 + 1 / 10000 + 255 / 32768)) c wq acc hacc Lin DT sw b bs εb
    hc hw htap hb u η a s z y εa Lo dd U hu ha hs hz hy hq
  have e : |sw| * ∑ k, |(wq k : ℝ)| * (DT * (1 + 1 / 10000 + 255 / 32768)) =
      DT * (1 + 1 / 10000 + 255 / 32768) * |sw| * ∑ k, |(wq k : ℝ)| := by
    rw [← sum_mul]
    ring
  rw [e] at h
  exact h

/-- **A quantize-once split-K layer as deployed** (`q8_pw_body` with two producer segments, or a concatenated
input in `q8_conv_body`). Segment `s` has its own u8 codes, floor `Lin s` and stored step `Δ s`, and is accumulated
exactly in int32 into `acc s`; the fp32 chain `f (s+1) = fma(cvt(acc s), Δ s, f s)` and `z = fma(f S, sw, bs)`
combine the segments. The output code represents `silu` of the exact real layer on its real inputs within the
bound below. -/
theorem deployed_splitK {S : ℕ} (K : Fin S → ℕ) (hK : ∀ s, K s ≤ 65793) (x e : ∀ s, Fin (K s) → ℝ)
    (c wq : ∀ s, Fin (K s) → ℤ) (acc : Fin S → ℤ)
    (hacc : ∀ s, acc s = Wrap.accum 32 0 ((List.finRange (K s)).map fun k => c s k * wq s k))
    (Lin Δ : Fin S → ℝ) (sw b bs εb : ℝ)
    (hc : ∀ s k, 0 ≤ c s k ∧ c s k ≤ 255) (hw : ∀ s k, -128 ≤ wq s k ∧ wq s k ≤ 127)
    (herr : ∀ s k, |Lin s + Δ s * c s k - x s k| ≤ e s k)
    (hb : |bs - (b + sw * ∑ s, Lin s * ∑ k, (wq s k : ℝ))| ≤ εb)
    (u η : ℝ) (hu : 0 ≤ u) (hη : 0 ≤ η) (a f : ℕ → ℝ) (hf0 : f 0 = 0)
    (ha : ∀ s : Fin S, |a s - acc s| ≤ u * |(acc s : ℝ)|)
    (hf : ∀ s : Fin S, |f ((s : ℕ) + 1) - (a s * Δ s + f s)| ≤ u * |a s * Δ s + f s| + η)
    (z y εa Lo dd U : ℝ) (hz : |z - (f S * sw + bs)| ≤ u * |f S * sw + bs| + η)
    (hy : |y - silu z| ≤ εa) (hq : |Lo + dd * U - y| ≤ dd * (1 / 2 + 1 / 10000)) :
    |Lo + dd * U - silu (∑ s, ∑ k, x s k * (sw * wq s k) + b)| ≤
      dd * (1 / 2 + 1 / 10000) + εa + 32 / 25 * ((|sw| * ∑ s, ∑ k, |(wq s k : ℝ)| * e s k + εb) +
        (((1 + u) ^ (S + 2) - 1) * (|sw| * ∑ s, |(acc s : ℝ) * Δ s|) + u * |bs| +
          (S * (1 + u) ^ (S + 1) * |sw| + 1) * η)) := by
  -- the fp32 chain, indexed by ℕ
  set accN : ℕ → ℝ := fun s => if h : s < S then (acc ⟨s, h⟩ : ℝ) else 0 with haccN
  set DN : ℕ → ℝ := fun s => if h : s < S then Δ ⟨s, h⟩ else 0 with hDN
  have ha' : ∀ s < S, |a s - accN s| ≤ u * |accN s| := by
    intro s hs
    simp only [haccN, hs, ↓reduceDIte]
    exact ha ⟨s, hs⟩
  have hf' : ∀ s < S, |f (s + 1) - (a s * DN s + f s)| ≤ u * |a s * DN s + f s| + η := by
    intro s hs
    simp only [hDN, hs, ↓reduceDIte]
    exact hf ⟨s, hs⟩
  have hfp := splitK_fp u η hu hη accN a DN f hf0 S ha' hf' sw bs z hz
  have hsum : ∑ s ∈ range S, accN s * DN s = ∑ s : Fin S, (acc s : ℝ) * Δ s := by
    rw [← Fin.sum_univ_eq_sum_range (fun s => accN s * DN s)]
    refine sum_congr rfl fun s _ => ?_
    simp [haccN, hDN, s.isLt]
  have hsumabs : ∑ s ∈ range S, |accN s * DN s| = ∑ s : Fin S, |(acc s : ℝ) * Δ s| := by
    rw [← Fin.sum_univ_eq_sum_range (fun s => |accN s * DN s|)]
    refine sum_congr rfl fun s _ => ?_
    simp [haccN, hDN, s.isLt]
  rw [hsum, hsumabs] at hfp
  -- the integer and real parts
  have hlay := splitK_error K hK x e c wq Lin Δ sw b hc hw herr
  simp only [← hacc] at hlay
  have hreal : |sw * ∑ s : Fin S, (acc s : ℝ) * Δ s + bs - (∑ s, ∑ k, x s k * (sw * wq s k) + b)| ≤
      |sw| * ∑ s, ∑ k, |(wq s k : ℝ)| * e s k + εb := by
    have hc' : ∑ s : Fin S, (acc s : ℝ) * Δ s = ∑ s, Δ s * (acc s : ℝ) :=
      sum_congr rfl fun s _ => mul_comm _ _
    have e1 : sw * ∑ s : Fin S, (acc s : ℝ) * Δ s + bs - (∑ s, ∑ k, x s k * (sw * wq s k) + b) =
        (sw * ∑ s, Δ s * (acc s : ℝ) + (b + sw * ∑ s, Lin s * ∑ k, (wq s k : ℝ)) -
          (∑ s, ∑ k, x s k * (sw * wq s k) + b)) + (bs - (b + sw * ∑ s, Lin s * ∑ k, (wq s k : ℝ))) := by
      rw [hc']
      ring
    rw [e1]
    exact (abs_add_le _ _).trans (add_le_add hlay hb)
  exact deployed_compose _ _ z y Lo dd U _ εa _ _ hq hy hfp hreal

end Fp32
