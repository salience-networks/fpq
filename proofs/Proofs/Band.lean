import Mathlib

/-!
# Letterbox band reuse

A letterboxed image has bands of constant padding. Every output position of a layer whose receptive field lies
inside such a band has the same value as in the *reference image*, the image that is padding everywhere, so it
can be copied from the reference instead of computed, exactly.

The statements are about plain functions, so they cover every arithmetic detail of the engine (integer codes,
per-pixel and per-tile grids, fp32 epilogues), provided the dependency sets given to each layer are correct.
The engine's analysis builds those sets with the rules below.

* `DependsOn f R`: the output of `f` at `q` is determined by the inputs at `R q`.
* `DependsOn.mono`, `DependsOn.comp`, `DependsOn.comb₂`: larger sets, stacked layers (receptive fields compose
  by union) and two-input layers (residual additions, concatenations).
* `dependsOn_shared`: outputs that share one quantization grid (a tile of 6 output pixels, or a Winograd row
  pair) depend on their own receptive field and on the inputs that set the shared grid.
* `band_reuse`: an input that agrees with the reference on a band gives the reference's output at every
  position whose receptive field lies in the band.
* `rows`, `rows_comp`, `rows_top`, `rows_bottom`: the input rows read by an output row of a `K`-tap,
  stride-`s`, padding-`p` layer; composition of two layers; when an output row reads only rows of the top
  or bottom band.
* The engine's C row plan, transcribed: `topC_spec`, `botC_spec` (the counts of skipped top and bottom rows are
  exactly the rows `rows_top` / `rows_bottom` allow), `gtop_spec`, `gbot_spec` (rounding to groups that share a
  grid), `read_spec` (the recorded read range covers every row read), and `top_reuse`, `bottom_reuse` (every
  row the plan skips has the reference's value).
-/

namespace Band

variable {P Q S α β γ : Type*}

/-- `f` maps input tensors `P → α` to output tensors `Q → β`; its output at `q` is determined by the inputs at
the positions in `R q`. -/
def DependsOn (f : (P → α) → Q → β) (R : Q → Set P) : Prop :=
  ∀ x y : P → α, ∀ q, (∀ p ∈ R q, x p = y p) → f x q = f y q

/-- A larger set of positions is also a valid dependency set. -/
theorem DependsOn.mono {f : (P → α) → Q → β} {R R' : Q → Set P} (hf : DependsOn f R)
    (h : ∀ q, R q ⊆ R' q) : DependsOn f R' :=
  fun x y q hxy => hf x y q fun p hp => hxy p (h q hp)

/-- Stacked layers: receptive fields compose by union. -/
theorem DependsOn.comp {f : (P → α) → Q → β} {g : (Q → β) → S → γ} {R : Q → Set P} {T : S → Set Q}
    (hf : DependsOn f R) (hg : DependsOn g T) :
    DependsOn (fun x => g (f x)) (fun s => ⋃ q ∈ T s, R q) := by
  intro x y s h
  exact hg (f x) (f y) s fun q hq => hf x y q fun p hp => h p (Set.mem_biUnion hq hp)

/-- Layers with two input tensors (residual additions, concatenations): the union of the two composed
receptive fields. -/
theorem DependsOn.comb₂ {Q₁ Q₂ β₁ β₂ : Type*} {f₁ : (P → α) → Q₁ → β₁} {f₂ : (P → α) → Q₂ → β₂}
    {R₁ : Q₁ → Set P} {R₂ : Q₂ → Set P} (h₁ : DependsOn f₁ R₁) (h₂ : DependsOn f₂ R₂)
    (g : (Q₁ → β₁) → (Q₂ → β₂) → Q → β) (A : Q → Set Q₁) (B : Q → Set Q₂)
    (hg : ∀ u u' v v' q, (∀ i ∈ A q, u i = u' i) → (∀ j ∈ B q, v j = v' j) → g u v q = g u' v' q) :
    DependsOn (fun x => g (f₁ x) (f₂ x)) (fun q => (⋃ i ∈ A q, R₁ i) ∪ ⋃ j ∈ B q, R₂ j) := by
  intro x y q h
  exact hg _ _ _ _ q
    (fun i hi => h₁ x y i fun p hp => h p (Or.inl (Set.mem_biUnion hi hp)))
    (fun j hj => h₂ x y j fun p hp => h p (Or.inr (Set.mem_biUnion hj hp)))

/-- Outputs that share one quantization grid. The output at `q` is `h q c x`, where the grid
`c = G x (t q)` of `q`'s group `t q` (a tile of output pixels, or a Winograd output-row pair) is determined
by the inputs at `D (t q)`, and for a fixed grid `h q c` is determined by the inputs at `R q`. The output
then depends on `R q ∪ D (t q)`: a position can be reused only if its whole group's grid inputs are. -/
theorem dependsOn_shared {τ Γ : Type*} (G : (P → α) → τ → Γ) (t : Q → τ) (D : τ → Set P)
    (hG : ∀ x y k, (∀ p ∈ D k, x p = y p) → G x k = G y k)
    (h : Q → Γ → (P → α) → β) (R : Q → Set P)
    (hh : ∀ q c x y, (∀ p ∈ R q, x p = y p) → h q c x = h q c y) :
    DependsOn (fun x q => h q (G x (t q)) x) (fun q => R q ∪ D (t q)) := by
  intro x y q hxy
  show h q (G x (t q)) x = h q (G y (t q)) y
  rw [hG x y (t q) fun p hp => hxy p (Or.inr hp)]
  exact hh q _ x y fun p hp => hxy p (Or.inl hp)

/-- **Band reuse.** If the input agrees with the reference input on a band, every output position whose
receptive field lies in the band has the reference's output value. -/
theorem band_reuse {f : (P → α) → Q → β} {R : Q → Set P} (hf : DependsOn f R) {x ref : P → α}
    {band : Set P} (hband : ∀ p ∈ band, x p = ref p) {q : Q} (hq : R q ⊆ band) : f x q = f ref q :=
  hf x ref q fun p hp => hband p (hq hp)

/-- The input rows read by output row `r` of a layer with `K` taps, stride `s` and padding `p`. -/
def rows (K s p r : ℤ) : Set ℤ := Set.Icc (s * r - p) (s * r - p + K - 1)

/-- Two stacked layers read the rows of a single layer with `s₁(K₂ − 1) + K₁` taps, stride `s₁s₂` and
padding `s₁p₂ + p₁`. -/
theorem rows_comp (K₁ s₁ p₁ K₂ s₂ p₂ r : ℤ) (hs₁ : 0 ≤ s₁) :
    (⋃ i ∈ rows K₂ s₂ p₂ r, rows K₁ s₁ p₁ i) ⊆
      rows (s₁ * (K₂ - 1) + K₁) (s₁ * s₂) (s₁ * p₂ + p₁) r := by
  intro h hh
  simp only [Set.mem_iUnion, rows, Set.mem_Icc] at hh ⊢
  obtain ⟨i, ⟨hi1, hi2⟩, hh1, hh2⟩ := hh
  constructor
  · nlinarith
  · nlinarith

/-- An output row reads only rows of the top band `{i < top}` once its last input row is above `top`. -/
theorem rows_top (K s p r top : ℤ) (h : s * r - p + K - 1 < top) : rows K s p r ⊆ Set.Iio top := by
  intro i hi
  simp only [rows, Set.mem_Icc] at hi
  exact Set.mem_Iio.mpr (lt_of_le_of_lt hi.2 h)

/-- An output row reads only rows of the bottom band `{i ≥ bot}` once its first input row is in it. -/
theorem rows_bottom (K s p r bot : ℤ) (h : bot ≤ s * r - p) : rows K s p r ⊆ Set.Ici bot := by
  intro i hi
  simp only [rows, Set.mem_Icc] at hi
  exact Set.mem_Ici.mpr (le_trans h hi.1)

/-! ## The engine's row plan (`research/qnative/runtime/q8_band.h`)

The C functions `q8b_top`, `q8b_bot`, `q8b_gtop`, `q8b_gbot` and `q8b_read` count rows with integer division.
They divide only nonnegative numerators by positive strides and group sizes, where C's truncating division is
the floor division `/` of `ℤ` used here. The definitions below transcribe them for unshifted sources (`sh = 0`;
the half-resolution residual case `sh > 0` does not occur in YOLO26n, s or m). The specifications say that the
counts are exactly the rows that `rows_top` and `rows_bottom` allow; `top_reuse` and `bottom_reuse` then give
the reference's value for every row the plan skips. -/

/-- `q8b_top`, for a source whose top band of `Ts` rows is shorter than the source: the number of leading output
rows of a `K`-tap, stride-`s`, padding-`p` layer with `OH` output rows that read only the band. -/
def topC (Ts K s p OH : ℤ) : ℤ :=
  min (if Ts - K + p < 0 then 0 else (Ts - K + p) / s + 1) OH

theorem topC_spec (Ts K s p OH r : ℤ) (hs : 0 < s) (hr : 0 ≤ r) :
    r < topC Ts K s p OH ↔ r < OH ∧ s * r - p + K - 1 < Ts := by
  unfold topC
  rw [lt_min_iff]
  set a := Ts - K + p with ha
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨h2, ?_⟩
    split_ifs at h1 with hneg
    · omega
    · set q := a / s with hq
      have h3 : r ≤ q := by omega
      have h4 := (Int.le_ediv_iff_mul_le hs).mp h3
      nlinarith
  · rintro ⟨h2, h1⟩
    refine ⟨?_, h2⟩
    split_ifs with hneg
    · nlinarith
    · have h3 : r * s ≤ a := by nlinarith
      have h4 := (Int.le_ediv_iff_mul_le hs).mpr h3
      omega

/-- `⌈f / s⌉ ≤ r` written with floor division, as the C code computes it. -/
theorem ceil_le (f s r : ℤ) (hs : 0 < s) : (f + s - 1) / s ≤ r ↔ f ≤ r * s := by
  rw [Int.ediv_le_iff_le_mul hs]
  constructor <;> intro h <;> linarith

/-- `q8b_bot`: the number of trailing output rows that read only the bottom band of `Bs` source rows. -/
def botC (Bs Hs s p OH : ℤ) : ℤ :=
  if (if Hs - Bs + p ≤ 0 then 0 else (Hs - Bs + p + s - 1) / s) ≥ OH then 0
  else OH - (if Hs - Bs + p ≤ 0 then 0 else (Hs - Bs + p + s - 1) / s)

theorem botC_spec (Bs Hs s p OH r : ℤ) (hs : 0 < s) (hr : 0 ≤ r) (hrO : r < OH) :
    OH - botC Bs Hs s p OH ≤ r ↔ Hs - Bs ≤ s * r - p := by
  unfold botC
  set f := Hs - Bs + p with hf
  have key : (if f ≤ 0 then 0 else (f + s - 1) / s) ≤ r ↔ f ≤ r * s := by
    split_ifs with h0
    · constructor
      · intro _; nlinarith
      · intro _; exact hr
    · exact ceil_le f s r hs
  have hfs : Hs - Bs ≤ s * r - p ↔ f ≤ r * s := by
    constructor <;> intro h <;> nlinarith
  rw [hfs]
  set c := (if f ≤ 0 then 0 else (f + s - 1) / s) with hc
  split_ifs with hcO
  · constructor
    · intro h; omega
    · intro h; have := key.mpr h; omega
  · constructor
    · intro h; exact key.mp (by omega)
    · intro h; have := key.mpr h; omega

/-- `q8b_gtop`: with grids shared by groups of `g` rows (rows `g j … g j + g − 1`, such as Winograd row pairs),
the first `t / g * g` rows are exactly the rows whose whole group lies among the first `t` rows. -/
theorem gtop_spec (t g r : ℤ) (hg : 0 < g) :
    r < t / g * g ↔ g * (r / g) + g - 1 < t := by
  rw [← Int.ediv_lt_iff_lt_mul hg]
  constructor
  · intro h
    have h1 : r / g + 1 ≤ t / g := h
    have h2 := (Int.le_ediv_iff_mul_le hg).mp h1
    nlinarith
  · intro h
    have h2 : (r / g + 1) * g ≤ t := by nlinarith
    have := (Int.le_ediv_iff_mul_le hg).mpr h2
    omega

/-- `q8b_gbot`: the trailing rows kept when the last `b` rows are pure and grids are shared by groups of `g`. -/
def gbotC (b g OH : ℤ) : ℤ :=
  if (OH - b + g - 1) / g * g ≥ OH then 0 else OH - (OH - b + g - 1) / g * g

/-- The last `gbotC` rows are exactly the rows whose group starts at or after the first pure row `OH − b`. -/
theorem gbot_spec (b g OH r : ℤ) (hg : 0 < g) (hrO : r < OH) :
    OH - gbotC b g OH ≤ r ↔ OH - b ≤ g * (r / g) := by
  unfold gbotC
  set c := (OH - b + g - 1) / g with hc
  have k1 : c * g ≤ r ↔ c ≤ r / g := (Int.le_ediv_iff_mul_le hg).symm
  have k2 : c ≤ r / g ↔ OH - b ≤ r / g * g := ceil_le (OH - b) g (r / g) hg
  have k3 : OH - b ≤ g * (r / g) ↔ OH - b ≤ r / g * g := by rw [mul_comm]
  rw [k3, ← k2, ← k1]
  split_ifs with hcO
  · constructor
    · intro h; omega
    · intro h; omega
  · constructor
    · intro h; omega
    · intro h; omega

/-- `q8b_read`: every source row inside the source (`0 ≤ i < Hs`) read by output rows `[r0, r1)` lies in the
range the C code records, `[max (s r0 − p) 0, min (max (s (r1 − 1) − p + K − 1) 0) (Hs − 1) + 1)`. -/
theorem read_spec (r0 r1 K s p Hs r k : ℤ) (hs : 0 < s) (hr0 : r0 ≤ r) (hr1 : r < r1)
    (hk0 : 0 ≤ k) (hkK : k < K) (hin0 : 0 ≤ s * r - p + k) (hinH : s * r - p + k < Hs) :
    max (s * r0 - p) 0 ≤ s * r - p + k ∧
      s * r - p + k < min (max (s * (r1 - 1) - p + K - 1) 0) (Hs - 1) + 1 := by
  constructor
  · apply max_le
    · nlinarith
    · exact hin0
  · have h1 : s * r - p + k ≤ max (s * (r1 - 1) - p + K - 1) 0 :=
      le_trans (by nlinarith) (le_max_left _ _)
    have h2 : s * r - p + k ≤ Hs - 1 := by omega
    have := le_min h1 h2
    omega

/-- **Skipped top rows are exact.** For a layer whose output row `r` depends on whole input rows
`rows K s p r`, and an input that agrees with the reference on the rows above `Ts` (padding rows included),
every row the plan skips at the top (`r < topC …`) has the reference's value. -/
theorem top_reuse {W V α β : Type*} (f : (ℤ × W → α) → ℤ × V → β) (K s p : ℤ)
    (hf : DependsOn f (fun q => {y | y.1 ∈ rows K s p q.1})) (x ref : ℤ × W → α) (Ts : ℤ)
    (hband : ∀ i w, i < Ts → x (i, w) = ref (i, w)) (OH r : ℤ) (hs : 0 < s) (hr : 0 ≤ r)
    (hrt : r < topC Ts K s p OH) (v : V) : f x (r, v) = f ref (r, v) := by
  have h := ((topC_spec Ts K s p OH r hs hr).mp hrt).2
  refine band_reuse hf (band := {y | y.1 < Ts}) ?_ ?_
  · rintro ⟨i, w⟩ hi
    exact hband i w hi
  · intro y hy
    exact rows_top K s p r Ts h hy

/-- **Skipped bottom rows are exact**, likewise with the rows from `Hs − Bs` on (padding rows included). -/
theorem bottom_reuse {W V α β : Type*} (f : (ℤ × W → α) → ℤ × V → β) (K s p : ℤ)
    (hf : DependsOn f (fun q => {y | y.1 ∈ rows K s p q.1})) (x ref : ℤ × W → α) (Bs Hs : ℤ)
    (hband : ∀ i w, Hs - Bs ≤ i → x (i, w) = ref (i, w)) (OH r : ℤ) (hs : 0 < s) (hr : 0 ≤ r)
    (hrO : r < OH) (hrb : OH - botC Bs Hs s p OH ≤ r) (v : V) : f x (r, v) = f ref (r, v) := by
  have h := (botC_spec Bs Hs s p OH r hs hr hrO).mp hrb
  refine band_reuse hf (band := {y | Hs - Bs ≤ y.1}) ?_ ?_
  · rintro ⟨i, w⟩ hi
    exact hband i w hi
  · intro y hy
    exact rows_bottom K s p r (Hs - Bs) h hy

end Band
