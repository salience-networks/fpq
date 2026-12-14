import Mathlib

/-!
# Per-model certificates for the deployed bias

`Fp32.deployed_pointwise`, `deployed_kxk` and `deployed_splitK` take, for each layer and output channel, the
hypothesis `hb : |bs - (b + sw·Σ_s L_s·Σ wq_s)| ≤ εb`: the stored fp32 converted bias `bs` against the model bias
`b`, the weight scale `sw` and the fp32 floors `L_s` the runtime grids actually use. They also assume that no
stored operand is subnormal (the runtime runs with FTZ+DAZ, under which a subnormal operand reads as zero).

The converter (`research/qnative/codegen.py` with `PT2N_FP_CERT_LEAN` set) writes, for every quantize-once
consumer and output channel, the raw binary32 bit patterns of `bs`, `b`, `sw` and each segment's floor `L_s`,
with the segment's integer column sum `Σ wq_s`. `z` decodes a bit pattern exactly (every finite binary32 value is
an integer multiple of `2^-149`), and `check` decides `hb`, the range of `bs` and the DAZ side conditions by
integer arithmetic, which the Lean kernel evaluates (`decide +kernel`). `hb_of_check` turns a checked certificate
into the real-valued hypotheses of the deployed theorems.

Trusted: that the emitted bit patterns and column sums are those of the arrays the converter stores in the
model's weight blob (it emits them from the same arrays, at the point it stores them).
-/

namespace Fp32Cert

/-- The binary32 exponent field of a bit pattern. -/
def expo (bits : ℕ) : ℕ := bits / 2 ^ 23 % 2 ^ 8

/-- The value of a finite binary32 bit pattern (exponent field below 255) times `2^149`: an integer. -/
def z (bits : ℕ) : ℤ :=
  let m : ℕ := bits % 2 ^ 23
  let mag : ℕ := if expo bits = 0 then m else (m + 2 ^ 23) * 2 ^ (expo bits - 1)
  if bits / 2 ^ 31 % 2 = 1 then -(mag : ℤ) else (mag : ℤ)

/-- The exact real value of a finite binary32 bit pattern. -/
noncomputable def val (bits : ℕ) : ℝ := (z bits : ℝ) / 2 ^ 149

/-- A 32-bit pattern of a finite float. -/
def finite (bits : ℕ) : Bool := decide (bits < 2 ^ 32) && decide (expo bits < 255)

/-- Zero or a normal float: never altered by DAZ. -/
def zeroOrNormal (bits : ℕ) : Bool := decide (expo bits ≠ 0) || decide (bits % 2 ^ 31 = 0)

/-- One output channel of a quantize-once consumer: bit patterns of the stored converted bias, the model bias
and the weight scale, and per producer segment the bit pattern of its floor and its column sum `Σ wq`. -/
structure Entry where
  bs : ℕ
  b : ℕ
  sw : ℕ
  segs : List (ℕ × ℤ)

/-- `2^298` times the error of the stored bias against the runtime grid. -/
def Entry.num (x : Entry) : ℤ :=
  z x.bs * 2 ^ 149 - (z x.b * 2 ^ 149 + z x.sw * (x.segs.map fun p => z p.1 * p.2).sum)

/-- The certificate check of one channel: finite operands, DAZ-safe operands (zero or normal stored bias,
normal weight scale and floors), `|bs| ≤ bmax` and `|bs - (b + sw·Σ L·Σwq)| ≤ εn/εd`. -/
def check (εn εd bmax : ℕ) (x : Entry) : Bool :=
  finite x.bs && finite x.b && finite x.sw && x.segs.all (fun p => finite p.1) &&
    zeroOrNormal x.bs && decide (expo x.sw ≠ 0) && x.segs.all (fun p => decide (expo p.1 ≠ 0)) &&
    decide ((z x.bs).natAbs ≤ bmax * 2 ^ 149) && decide (x.num.natAbs * εd ≤ εn * 2 ^ 298)

lemma sum_val (l : List (ℕ × ℤ)) :
    (l.map fun p => val p.1 * (p.2 : ℝ)).sum = (((l.map fun p => z p.1 * p.2).sum : ℤ) : ℝ) / 2 ^ 149 := by
  induction l with
  | nil => simp
  | cons p l ih =>
    rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons, Int.cast_add, Int.cast_mul, val]
    ring

lemma le_of_nat {N : ℤ} {εn εd k : ℕ} (hd : 0 < εd) (h : N.natAbs * εd ≤ εn * 2 ^ k) :
    |(N : ℝ) / 2 ^ k| ≤ (εn : ℝ) / εd := by
  have h' : ((N.natAbs * εd : ℕ) : ℝ) ≤ ((εn * 2 ^ k : ℕ) : ℝ) := Nat.cast_le.mpr h
  rw [Nat.cast_mul, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat, Nat.cast_natAbs, Int.cast_abs] at h'
  generalize hK : (2 : ℝ) ^ k = K at h' ⊢
  have hK0 : 0 < K := hK ▸ by positivity
  rw [abs_div, abs_of_pos hK0, div_le_div_iff₀ hK0 (by exact_mod_cast hd)]
  exact h'

/-- A checked certificate gives the real-valued hypotheses of the deployed theorems for every channel. -/
theorem hb_of_check {εn εd bmax : ℕ} (hd : 0 < εd) {l : List Entry} (h : l.all (check εn εd bmax) = true)
    (x : Entry) (hx : x ∈ l) :
    |val x.bs - (val x.b + val x.sw * (x.segs.map fun p => val p.1 * (p.2 : ℝ)).sum)| ≤ (εn : ℝ) / εd ∧
      |val x.bs| ≤ bmax := by
  have h1 := List.all_eq_true.mp h x hx
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at h1
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨-, -⟩, -⟩, -⟩, -⟩, -⟩, -⟩, hB⟩, hE⟩ := h1
  constructor
  · have e : val x.bs - (val x.b + val x.sw * (x.segs.map fun p => val p.1 * (p.2 : ℝ)).sum) =
        (x.num : ℝ) / 2 ^ 298 := by
      have hK' : (2 : ℝ) ^ 298 = 2 ^ 149 * 2 ^ 149 := by rw [← pow_add]
      rw [sum_val]
      unfold val Entry.num
      rw [Int.cast_sub, Int.cast_add, Int.cast_mul, Int.cast_mul, Int.cast_mul, Int.cast_pow, Int.cast_ofNat, hK']
      generalize hK : (2 : ℝ) ^ 149 = K
      have hK0 : K ≠ 0 := hK ▸ by positivity
      field_simp
    rw [e]
    exact le_of_nat hd hE
  · have := le_of_nat (N := z x.bs) (εn := bmax) (εd := 1) (k := 149) one_pos (by rw [Nat.mul_one]; exact hB)
    rw [Nat.cast_one, div_one] at this
    exact this

/-- The fp32 constant `-0.28f` of the runtime grids is `-9395241·2^-25`. -/
example : z 0xBE8F5C29 = -9395241 * 2 ^ 124 := by decide +kernel

example : (check 7 10000000 21 ⟨0x3F800000, 0x3F800000, 0x3F800000, []⟩) = true := by decide +kernel

end Fp32Cert
