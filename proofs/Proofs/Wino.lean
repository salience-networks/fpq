import Mathlib
import Proofs.Wrap

/-!
# Carry-sparse Winograd: an exact 25-product 3×3 convolution on 8-bit operands

A 3×3 convolution computes each 2×2 block of outputs with 36 products per input channel. This file
proves an exact algorithm that uses 25, in which every activation operand is either a raw code or a
same-channel difference of codes (never a sum), and every sum of weights is precomputed offline.

* The kernel is split into a 2×2 part, a vertical 2-tap part, a horizontal 2-tap part and one tap.
  The 2×2 part uses the nested fast FIR `F(2,2) ⊗ F(2,2)` with points `{0, 1, ∞}` (9 products);
  each 2-tap part uses `F(2,2)` per output column or row (2 × 3 products); the tap is direct (4).
  `core_exact` proves the 25-product formula for any inputs; `wino25_stride1` and `wino25_stride2`
  instantiate it for a stride-1 3×3 correlation and, through the input phases, for stride 2.
* Differences of `u8` codes need 9 or 10 bits. `carry_split` feeds such a value `t` to an 8-bit
  operand as `(t + 128) mod 256` and repairs it exactly with the carry `⌊(t + 128) / 256⌋`, which is
  zero whenever `t` fits in a signed byte (`no_carry_iff`). `class_sum_split` turns any class of
  products, summed over channels, into a `u8 × s8` dot product (int32-exact by `main_fits_i32`),
  static residual tiles for weight sums outside `s8`, a sparse list of carry corrections and a
  static bias.
* `operand_not_affine`: the operand map is not affine in `t`. The lower bound in `Barrier.lean`
  assumes operands that are affine in the codes and fit their registers for *every* input, so it does
  not apply: the algorithm is exact for every input, but it is cheaper only when carries are rare.
-/

open Finset

namespace Wino

/-! ## One-dimensional `F(2,2)` with points `{0, 1, ∞}` -/

/-- Input transform: two neighbour differences and one raw value. -/
def dt (d0 d1 d2 : ℤ) : ℕ → ℤ
  | 0 => d0 - d1
  | 1 => d1
  | _ => d2 - d1

/-- Weight transform (offline): sums of weights only appear here. -/
def gt (g0 g1 : ℤ) : ℕ → ℤ
  | 0 => g0
  | 1 => g0 + g1
  | _ => g1

/-- `F(2,2)`: two outputs of a 2-tap correlation from three products. -/
theorem f22 (d0 d1 d2 g0 g1 : ℤ) :
    dt d0 d1 d2 0 * gt g0 g1 0 + dt d0 d1 d2 1 * gt g0 g1 1 = g0 * d0 + g1 * d1 ∧
    dt d0 d1 d2 1 * gt g0 g1 1 + dt d0 d1 d2 2 * gt g0 g1 2 = g0 * d1 + g1 * d2 := by
  simp only [dt, gt]
  constructor <;> ring

/-! ## The 25-product core -/

/-- Inputs of the core for one 2×2 output block: a 3×3 patch `P` for the 2×2 kernel part, columns
`R · j` (three tall, one per output column) for the vertical 2-tap part, rows `B i ·` (three wide, one
per output row) for the horizontal 2-tap part, and `C` for the single tap. -/
structure Core where
  P : ℕ → ℕ → ℤ
  R : ℕ → ℕ → ℤ
  B : ℕ → ℕ → ℤ
  C : ℕ → ℕ → ℤ

/-- The matching kernel pieces. -/
structure Kern where
  k2 : ℕ → ℕ → ℤ
  kr : ℕ → ℤ
  kb : ℕ → ℤ
  kc : ℤ

/-- What the core must produce at output `(i, j)` of the block. -/
def target (x : Core) (g : Kern) (i j : ℕ) : ℤ :=
  (∑ r ∈ range 2, ∑ s ∈ range 2, g.k2 r s * x.P (i + r) (j + s))
  + (∑ r ∈ range 2, g.kr r * x.R (i + r) j)
  + (∑ s ∈ range 2, g.kb s * x.B i (j + s))
  + g.kc * x.C i j

/-- Activation operand of the nested product `(α, β)` of the 2×2 part: the column transform of the
row transform. Entries are raw codes, differences, or mixed differences `a - b - c + d`. -/
def v (x : Core) (α β : ℕ) : ℤ :=
  dt (dt (x.P 0 0) (x.P 1 0) (x.P 2 0) α) (dt (x.P 0 1) (x.P 1 1) (x.P 2 1) α)
    (dt (x.P 0 2) (x.P 1 2) (x.P 2 2) α) β

/-- Weight operand of the nested product `(α, β)` (offline). -/
def G (g : Kern) (α β : ℕ) : ℤ :=
  gt (gt (g.k2 0 0) (g.k2 1 0) α) (gt (g.k2 0 1) (g.k2 1 1) α) β

/-- The 9 products of the 2×2 part. -/
def m (x : Core) (g : Kern) (α β : ℕ) : ℤ := v x α β * G g α β

/-- The 3 products of the vertical 2-tap part in output column `j`. -/
def n (x : Core) (g : Kern) (j α : ℕ) : ℤ :=
  dt (x.R 0 j) (x.R 1 j) (x.R 2 j) α * gt (g.kr 0) (g.kr 1) α

/-- The 3 products of the horizontal 2-tap part in output row `i`. -/
def q (x : Core) (g : Kern) (i β : ℕ) : ℤ :=
  dt (x.B i 0) (x.B i 1) (x.B i 2) β * gt (g.kb 0) (g.kb 1) β

/-- The single-tap product at output `(i, j)`. -/
def c (x : Core) (g : Kern) (i j : ℕ) : ℤ := x.C i j * g.kc

/-! The 25 products grouped by the set of outputs they feed: four classes of 4 products that feed one
output each, four classes of 2 that feed two, and one product that feeds all four. Each class summed
over the input channels is one ordinary GEMM. -/

def A00 (x : Core) (g : Kern) : ℤ := m x g 0 0 + n x g 0 0 + q x g 0 0 + c x g 0 0
def A01 (x : Core) (g : Kern) : ℤ := m x g 0 2 + n x g 1 0 + q x g 0 2 + c x g 0 1
def A10 (x : Core) (g : Kern) : ℤ := m x g 2 0 + n x g 0 2 + q x g 1 0 + c x g 1 0
def A11 (x : Core) (g : Kern) : ℤ := m x g 2 2 + n x g 1 2 + q x g 1 2 + c x g 1 1
def S01 (x : Core) (g : Kern) : ℤ := m x g 0 1 + q x g 0 1
def S21 (x : Core) (g : Kern) : ℤ := m x g 2 1 + q x g 1 1
def S10 (x : Core) (g : Kern) : ℤ := m x g 1 0 + n x g 0 1
def S12 (x : Core) (g : Kern) : ℤ := m x g 1 2 + n x g 1 1
def S11 (x : Core) (g : Kern) : ℤ := m x g 1 1

/-- The output transform: each output adds its own class, its row class, its column class and `S11`. -/
def y25 (x : Core) (g : Kern) : ℕ → ℕ → ℤ
  | 0, 0 => A00 x g + S01 x g + S10 x g + S11 x g
  | 0, _ => A01 x g + S01 x g + S12 x g + S11 x g
  | _, 0 => A10 x g + S21 x g + S10 x g + S11 x g
  | _, _ => A11 x g + S21 x g + S12 x g + S11 x g

/-- **The core is exact**: the 25 products reproduce all four outputs of the block. -/
theorem core_exact (x : Core) (g : Kern) (i j : ℕ) (hi : i < 2) (hj : j < 2) :
    y25 x g i j = target x g i j := by
  interval_cases i <;> interval_cases j <;>
    simp [y25, target, A00, A01, A10, A11, S01, S21, S10, S12, S11, m, n, q, c, v, G, dt, gt,
      Finset.sum_range_succ] <;> ring

/-! ## Stride 1 and stride 2 -/

/-- A 3×3 correlation at stride `st`, output `(i, j)` of a block whose corner is the origin. -/
def direct (st : ℕ) (x w : ℕ → ℕ → ℤ) (i j : ℕ) : ℤ :=
  ∑ r ∈ range 3, ∑ s ∈ range 3, w r s * x (st * i + r) (st * j + s)

/-- Stride 1: the 2×2 part reads the top-left 3×3 of the 4×4 patch, the vertical part the right
columns, the horizontal part the bottom rows, the tap the bottom-right 2×2. -/
def core1 (x : ℕ → ℕ → ℤ) : Core :=
  ⟨x, fun a j => x a (j + 2), fun i b => x (i + 2) b, fun i j => x (i + 2) (j + 2)⟩

def kern1 (w : ℕ → ℕ → ℤ) : Kern := ⟨w, fun r => w r 2, fun s => w 2 s, w 2 2⟩

/-- Stride 2 by input phase: even rows and columns feed the 2×2 kernel `w (2r) (2s)`, even rows and
odd columns the vertical taps `w (2r) 1`, odd rows and even columns the horizontal taps `w 1 (2s)`,
odd rows and columns the centre tap. -/
def core2 (x : ℕ → ℕ → ℤ) : Core :=
  ⟨fun a b => x (2 * a) (2 * b), fun a j => x (2 * a) (2 * j + 1), fun i b => x (2 * i + 1) (2 * b),
    fun i j => x (2 * i + 1) (2 * j + 1)⟩

def kern2 (w : ℕ → ℕ → ℤ) : Kern :=
  ⟨fun r s => w (2 * r) (2 * s), fun r => w (2 * r) 1, fun s => w 1 (2 * s), w 1 1⟩

theorem target_core1 (x w : ℕ → ℕ → ℤ) (i j : ℕ) (hi : i < 2) (hj : j < 2) :
    target (core1 x) (kern1 w) i j = direct 1 x w i j := by
  interval_cases i <;> interval_cases j <;>
    simp [target, direct, core1, kern1, Finset.sum_range_succ] <;> ring

theorem target_core2 (x w : ℕ → ℕ → ℤ) (i j : ℕ) (hi : i < 2) (hj : j < 2) :
    target (core2 x) (kern2 w) i j = direct 2 x w i j := by
  interval_cases i <;> interval_cases j <;>
    simp [target, direct, core2, kern2, Finset.sum_range_succ] <;> ring

/-- **Stride 1**: 25 products give the 2×2 output block of a 3×3 correlation exactly (36 direct). -/
theorem wino25_stride1 (x w : ℕ → ℕ → ℤ) (i j : ℕ) (hi : i < 2) (hj : j < 2) :
    y25 (core1 x) (kern1 w) i j = direct 1 x w i j := by
  rw [core_exact _ _ i j hi hj, target_core1 x w i j hi hj]

/-- **Stride 2**: likewise, through the four input phases. -/
theorem wino25_stride2 (x w : ℕ → ℕ → ℤ) (i j : ℕ) (hi : i < 2) (hj : j < 2) :
    y25 (core2 x) (kern2 w) i j = direct 2 x w i j := by
  rw [core_exact _ _ i j hi hj, target_core2 x w i j hi hj]

/-- **Many channels**: summing the per-channel algorithm over input channels gives the multi-channel
convolution, so each class is one GEMM over (channel, product) pairs. -/
theorem wino25_channels {ι : Type*} (s : Finset ι) (st : ℕ) (hst : st = 1 ∨ st = 2)
    (x w : ι → ℕ → ℕ → ℤ) (i j : ℕ) (hi : i < 2) (hj : j < 2) :
    ∑ ch ∈ s, y25 (if st = 1 then core1 (x ch) else core2 (x ch))
        (if st = 1 then kern1 (w ch) else kern2 (w ch)) i j
      = ∑ ch ∈ s, direct st (x ch) (w ch) i j := by
  refine Finset.sum_congr rfl fun ch _ => ?_
  rcases hst with rfl | rfl
  · simpa using wino25_stride1 (x ch) (w ch) i j hi hj
  · simpa using wino25_stride2 (x ch) (w ch) i j hi hj

/-! ## Operand ranges -/

/-- Every activation operand of the 2×2 part is within `±510` for `u8` codes (a mixed difference
`a - b - c + d` at worst), so it needs at most 10 bits. -/
theorem v_range (x : Core) (hP : ∀ a b, 0 ≤ x.P a b ∧ x.P a b ≤ 255) (α β : ℕ) :
    -510 ≤ v x α β ∧ v x α β ≤ 510 := by
  have h := fun a b => hP a b
  simp only [v]
  rcases α with _ | _ | α <;> rcases β with _ | _ | β <;> simp only [dt] <;>
    constructor <;> linarith [h 0 0, h 0 1, h 0 2, h 1 0, h 1 1, h 1 2, h 2 0, h 2 1, h 2 2]

/-! ## The carry split: a 10-bit operand on an 8-bit port -/

/-- The 8-bit operand fed to `vpdpbusd` for a transformed activation `t`. -/
def lo (t : ℤ) : ℤ := (t + 128) % 256

/-- The carry: zero unless `t` leaves the signed-byte range. -/
def hi (t : ℤ) : ℤ := (t + 128) / 256

theorem lo_u8 (t : ℤ) : 0 ≤ lo t ∧ lo t ≤ 255 := by
  unfold lo; omega

/-- **Carry split**: `t · g = lo t · g + 256 · hi t · g − 128 · g` for all integers. -/
theorem carry_split (t g : ℤ) : t * g = lo t * g + 256 * hi t * g - 128 * g := by
  have h := Int.emod_add_mul_ediv (t + 128) 256
  simp only [lo, hi]
  linear_combination (-g) * h

/-- No carry exactly when `t` fits in a signed byte. -/
theorem no_carry_iff (t : ℤ) : hi t = 0 ↔ -128 ≤ t ∧ t ≤ 127 := by
  unfold hi; omega

/-- Carries of 10-bit operands are small: `|t| ≤ 510` gives `hi t ∈ [-2, 2]`. -/
theorem hi_range (t : ℤ) (h1 : -510 ≤ t) (h2 : t ≤ 510) : -2 ≤ hi t ∧ hi t ≤ 2 := by
  unfold hi; omega

/-- **The operand map is not affine**, so the multiplication lower bound of `Barrier.lean` (operands
affine in the codes that fit their registers for every input) does not cover this algorithm. -/
theorem operand_not_affine : ¬ ∃ a b : ℤ, ∀ t : ℤ, -510 ≤ t → t ≤ 510 → lo t = a * t + b := by
  rintro ⟨a, b, h⟩
  have h1 := h 127 (by norm_num) (by norm_num)
  have h2 := h 128 (by norm_num) (by norm_num)
  have h3 := h 129 (by norm_num) (by norm_num)
  simp only [lo] at h1 h2 h3
  norm_num at h1 h2 h3
  omega

/-- Clamp to the signed-byte range: the part of an offline weight sum that the `s8` operand carries. -/
def clamp8 (g : ℤ) : ℤ := max (-128) (min 127 g)

theorem clamp8_s8 (g : ℤ) : -128 ≤ clamp8 g ∧ clamp8 g ≤ 127 := by
  unfold clamp8; omega

/-- **Class GEMM, exactly**: a class of products summed over its (channel, product) index set `s`
equals a `u8 × s8` GEMM on `(lo t, clamp8 G)`, plus static residual tiles for weight sums outside `s8`,
plus the carry corrections of the (rare) operands outside the signed-byte range, minus a static bias. -/
theorem class_sum_split {ι : Type*} (s : Finset ι) (t Gw : ι → ℤ) :
    ∑ k ∈ s, t k * Gw k =
      ∑ k ∈ s, lo (t k) * clamp8 (Gw k)
      + ∑ k ∈ s, lo (t k) * (Gw k - clamp8 (Gw k))
      + 256 * ∑ k ∈ s.filter (fun k => hi (t k) ≠ 0), hi (t k) * Gw k
      - 128 * ∑ k ∈ s, Gw k := by
  have hc : ∑ k ∈ s.filter (fun k => hi (t k) ≠ 0), hi (t k) * Gw k = ∑ k ∈ s, hi (t k) * Gw k := by
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs with h
    · rfl
    · push Not at h; simp [h]
  rw [hc, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [carry_split (t k) (Gw k)]
  ring

/-- The main GEMM of a class never leaves `i32` for depths up to 65793 (`4 · IC` for the largest
classes, so any `IC ≤ 16448`), so the wrapped `vpdpbusd` accumulation holds it exactly. -/
theorem main_fits_i32 {ι : Type*} (s : Finset ι) (t Gw : ι → ℤ) (hK : s.card ≤ 65793) :
    Wrap.accum 32 0 (s.toList.map fun k => lo (t k) * clamp8 (Gw k))
      = ∑ k ∈ s, lo (t k) * clamp8 (Gw k) := by
  have hfit := Wrap.dot_fits_i32 s (fun k => clamp8 (Gw k)) (fun k => lo (t k)) hK
    (fun k _ => clamp8_s8 (Gw k)) (fun k _ => lo_u8 (t k))
  have hcomm : ∑ k ∈ s, clamp8 (Gw k) * lo (t k) = ∑ k ∈ s, lo (t k) * clamp8 (Gw k) :=
    Finset.sum_congr rfl fun k _ => mul_comm _ _
  rw [hcomm] at hfit
  have hsum : (s.toList.map fun k => lo (t k) * clamp8 (Gw k)).sum
      = ∑ k ∈ s, lo (t k) * clamp8 (Gw k) := Finset.sum_map_toList s _
  rw [Wrap.accum_exact_i32 _ (by rw [hsum]; exact hfit.1) (by rw [hsum]; exact hfit.2), hsum]

/-! ## Two levels of nesting: 64 products for a 4×4 block (stride 1)

Nesting `F(2,2)` once more, over pairs of taps and pairs of outputs, gives four outputs of a 3-tap
correlation from 8 products (12 direct, 10 with one level). The outer `F(2,2)` combines the tap pairs
`(g₀, g₁)` and `(g₂, 0)`; the inner one runs on blocks of three inputs; the product of the zero tap drops
out. The activation operands are a raw code, differences at distance 1 and 2, and second differences
`a − b − c + d`; the weight operands are sums of up to three taps, computed offline. The 2-D algorithm is
the tensor product: 64 products for a 4×4 output block of a 3×3 correlation (144 direct, 100 with one
level). It helps only at stride 1: a stride-2 correlation splits into 2-tap and 1-tap input phases,
where one level is already the best these points allow. -/

/-- The 8 activation operands of the two-level algorithm, from the inputs `d 0 … d 5`. -/
def dt4 (d : ℕ → ℤ) : ℕ → ℤ
  | 0 => d 0 - d 1 - d 2 + d 3
  | 1 => d 1 - d 3
  | 2 => d 2 - d 1 - d 4 + d 3
  | 3 => d 2 - d 3
  | 4 => d 3
  | 5 => d 4 - d 3
  | 6 => d 4 - d 2 - d 5 + d 3
  | _ => d 5 - d 3

/-- The 8 weight operands (offline sums of taps). -/
def gt4 (g : ℕ → ℤ) : ℕ → ℤ
  | 0 => g 0
  | 1 => g 0 + g 1
  | 2 => g 1
  | 3 => g 0 + g 2
  | 4 => g 0 + g 1 + g 2
  | 5 => g 1
  | 6 => g 2
  | _ => g 2

/-- The output transform: output `i` adds the products `k` with `at4 i k = 1`. -/
def at4 : ℕ → ℕ → ℤ
  | 0, 0 => 1 | 0, 1 => 1 | 0, 3 => 1 | 0, 4 => 1
  | 1, 1 => 1 | 1, 2 => 1 | 1, 4 => 1 | 1, 5 => 1
  | 2, 3 => 1 | 2, 4 => 1 | 2, 6 => 1 | 2, 7 => 1
  | 3, 4 => 1 | 3, 5 => 1 | 3, 7 => 1
  | _, _ => 0

/-- **Four outputs of a 3-tap correlation from 8 products.** -/
theorem f43 (d g : ℕ → ℤ) (i : ℕ) (hi4 : i < 4) :
    ∑ k ∈ range 8, at4 i k * (dt4 d k * gt4 g k) = ∑ r ∈ range 3, g r * d (i + r) := by
  interval_cases i <;> simp [at4, dt4, gt4, Finset.sum_range_succ] <;> ring

/-- **A 4×4 output block from 64 products**: the tensor product of `f43` with itself computes a 4×4 block
of a 3×3 correlation exactly. The activation operand of product `(α, β)` applies `dt4` along a row and then
across rows; the weight operand applies `gt4` likewise. -/
theorem wino64 (x g : ℕ → ℕ → ℤ) (i j : ℕ) (hi4 : i < 4) (hj4 : j < 4) :
    ∑ α ∈ range 8, ∑ β ∈ range 8, at4 i α * at4 j β *
        (dt4 (fun a => dt4 (x a) β) α * gt4 (fun r => gt4 (g r) β) α)
      = ∑ r ∈ range 3, ∑ s ∈ range 3, g r s * x (i + r) (j + s) := by
  have h1 : ∀ β, ∑ α ∈ range 8, at4 i α *
      (dt4 (fun a => dt4 (x a) β) α * gt4 (fun r => gt4 (g r) β) α)
      = ∑ r ∈ range 3, gt4 (g r) β * dt4 (x (i + r)) β :=
    fun β => f43 (fun a => dt4 (x a) β) (fun r => gt4 (g r) β) i hi4
  have h2 : ∀ r, ∑ β ∈ range 8, at4 j β * (dt4 (x (i + r)) β * gt4 (g r) β)
      = ∑ s ∈ range 3, g r s * x (i + r) (j + s) :=
    fun r => f43 (x (i + r)) (g r) j hj4
  calc ∑ α ∈ range 8, ∑ β ∈ range 8, at4 i α * at4 j β *
          (dt4 (fun a => dt4 (x a) β) α * gt4 (fun r => gt4 (g r) β) α)
      = ∑ β ∈ range 8, at4 j β * ∑ α ∈ range 8, at4 i α *
          (dt4 (fun a => dt4 (x a) β) α * gt4 (fun r => gt4 (g r) β) α) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun β _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun α _ => ?_
        ring
    _ = ∑ β ∈ range 8, at4 j β * ∑ r ∈ range 3, gt4 (g r) β * dt4 (x (i + r)) β := by
        refine Finset.sum_congr rfl fun β _ => ?_
        rw [h1 β]
    _ = ∑ r ∈ range 3, ∑ β ∈ range 8, at4 j β * (dt4 (x (i + r)) β * gt4 (g r) β) := by
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun β _ => ?_
        ring
    _ = ∑ r ∈ range 3, ∑ s ∈ range 3, g r s * x (i + r) (j + s) :=
        Finset.sum_congr rfl fun r _ => h2 r

/-- **Stride 1**: 64 products give the 4×4 output block of a 3×3 correlation exactly (144 direct). -/
theorem wino64_stride1 (x w : ℕ → ℕ → ℤ) (i j : ℕ) (hi4 : i < 4) (hj4 : j < 4) :
    ∑ α ∈ range 8, ∑ β ∈ range 8, at4 i α * at4 j β *
        (dt4 (fun a => dt4 (x a) β) α * gt4 (fun r => gt4 (w r) β) α) = direct 1 x w i j := by
  rw [wino64 x w i j hi4 hj4]
  simp only [direct, one_mul]

/-- The activation operands of the 4×4 algorithm are sums of 16 codes with coefficients `±1` at most (8 of
each sign), so for `u8` codes they lie in `[-2040, 2040]`. -/
theorem v64_range (x : ℕ → ℕ → ℤ) (hx : ∀ a b, 0 ≤ x a b ∧ x a b ≤ 255) (α β : ℕ) :
    -2040 ≤ dt4 (fun a => dt4 (x a) β) α ∧ dt4 (fun a => dt4 (x a) β) α ≤ 2040 := by
  have l := fun a b => (hx a b).1
  have u := fun a b => (hx a b).2
  rcases α with _ | _ | _ | _ | _ | _ | _ | α <;> rcases β with _ | _ | _ | _ | _ | _ | _ | β <;>
    simp only [dt4] <;> constructor <;>
    linarith [l 0 0, l 0 1, l 0 2, l 0 3, l 0 4, l 0 5, l 1 0, l 1 1, l 1 2, l 1 3, l 1 4, l 1 5,
      l 2 0, l 2 1, l 2 2, l 2 3, l 2 4, l 2 5, l 3 0, l 3 1, l 3 2, l 3 3, l 3 4, l 3 5,
      l 4 0, l 4 1, l 4 2, l 4 3, l 4 4, l 4 5, l 5 0, l 5 1, l 5 2, l 5 3, l 5 4, l 5 5,
      u 0 0, u 0 1, u 0 2, u 0 3, u 0 4, u 0 5, u 1 0, u 1 1, u 1 2, u 1 3, u 1 4, u 1 5,
      u 2 0, u 2 1, u 2 2, u 2 3, u 2 4, u 2 5, u 3 0, u 3 1, u 3 2, u 3 3, u 3 4, u 3 5,
      u 4 0, u 4 1, u 4 2, u 4 3, u 4 4, u 4 5, u 5 0, u 5 1, u 5 2, u 5 3, u 5 4, u 5 5]

/-- Their carries stay small: `|t| ≤ 2040` gives `hi t ∈ [-8, 8]`, so `carry_split`, `class_sum_split`
and `main_fits_i32` apply to the 64-product classes as they do to the 25-product ones. -/
theorem hi_range8 (t : ℤ) (h1 : -2040 ≤ t) (h2 : t ≤ 2040) : -8 ≤ hi t ∧ hi t ≤ 8 := by
  unfold hi; omega

/-- **Tensor products of exact 1-D schemes are exact 2-D schemes.** If `n` products `D d k · G g k`,
combined by the output transform `A`, give `m` outputs of an `r`-tap correlation for all inputs, then the
`n²` products of the tensor scheme give the `m × m` output block of an `r × r` correlation. -/
theorem tensor_exact (n m r : ℕ) (D G : (ℕ → ℤ) → ℕ → ℤ) (A : ℕ → ℕ → ℤ)
    (h1d : ∀ d g : ℕ → ℤ, ∀ i, i < m →
      ∑ k ∈ range n, A i k * (D d k * G g k) = ∑ t ∈ range r, g t * d (i + t))
    (x g : ℕ → ℕ → ℤ) (i j : ℕ) (hi' : i < m) (hj' : j < m) :
    ∑ α ∈ range n, ∑ β ∈ range n, A i α * A j β *
        (D (fun a => D (x a) β) α * G (fun t => G (g t) β) α)
      = ∑ t ∈ range r, ∑ s ∈ range r, g t s * x (i + t) (j + s) := by
  have h1 : ∀ β, ∑ α ∈ range n, A i α * (D (fun a => D (x a) β) α * G (fun t => G (g t) β) α)
      = ∑ t ∈ range r, G (g t) β * D (x (i + t)) β :=
    fun β => h1d (fun a => D (x a) β) (fun t => G (g t) β) i hi'
  have h2 : ∀ t, ∑ β ∈ range n, A j β * (D (x (i + t)) β * G (g t) β)
      = ∑ s ∈ range r, g t s * x (i + t) (j + s) :=
    fun t => h1d (x (i + t)) (g t) j hj'
  calc ∑ α ∈ range n, ∑ β ∈ range n, A i α * A j β *
          (D (fun a => D (x a) β) α * G (fun t => G (g t) β) α)
      = ∑ β ∈ range n, A j β * ∑ α ∈ range n, A i α *
          (D (fun a => D (x a) β) α * G (fun t => G (g t) β) α) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun β _ => ?_
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun α _ => ?_
        ring
    _ = ∑ β ∈ range n, A j β * ∑ t ∈ range r, G (g t) β * D (x (i + t)) β := by
        refine Finset.sum_congr rfl fun β _ => ?_
        rw [h1 β]
    _ = ∑ t ∈ range r, ∑ β ∈ range n, A j β * (D (x (i + t)) β * G (g t) β) := by
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun β _ => ?_
        ring
    _ = ∑ t ∈ range r, ∑ s ∈ range r, g t s * x (i + t) (j + s) :=
        Finset.sum_congr rfl fun t _ => h2 t

/-- The 8-product form with the third outer slot computed directly (`g₂(x₄ − x₂)` feeds `y₂` alone and
`g₂(x₅ − x₃)` feeds `y₃` alone): the same count, but one fewer second difference, so in 2-D only 4 of the
64 operands combine 16 codes instead of 9. Weights as `gt4`. -/
def dt4b (d : ℕ → ℤ) : ℕ → ℤ
  | 6 => d 4 - d 2
  | k => dt4 d k

def at4b : ℕ → ℕ → ℤ
  | 2, 7 => 0
  | i, k => at4 i k

theorem f43b (d g : ℕ → ℤ) (i : ℕ) (hi4 : i < 4) :
    ∑ k ∈ range 8, at4b i k * (dt4b d k * gt4 g k) = ∑ r ∈ range 3, g r * d (i + r) := by
  interval_cases i <;> simp [at4b, at4, dt4b, dt4, gt4, Finset.sum_range_succ] <;> ring

/-- **The improved 64-product 4×4 block**, by `tensor_exact`. -/
theorem wino64b (x g : ℕ → ℕ → ℤ) (i j : ℕ) (hi4 : i < 4) (hj4 : j < 4) :
    ∑ α ∈ range 8, ∑ β ∈ range 8, at4b i α * at4b j β *
        (dt4b (fun a => dt4b (x a) β) α * gt4 (fun r => gt4 (g r) β) α)
      = ∑ r ∈ range 3, ∑ s ∈ range 3, g r s * x (i + r) (j + s) :=
  tensor_exact 8 4 3 dt4b gt4 at4b (fun d g i hi4 => f43b d g i hi4) x g i j hi4 hj4

end Wino
