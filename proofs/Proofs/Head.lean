import Mathlib

/-!
# The YOLO end2end head: exact rewrites of the selection (round 8)

The head scores 8400 anchors × 80 classes with `σ` (the runtime's fp32 sigmoid `pt2n_sigmoid_ps`), keeps the
1000 anchors with the largest class maximum (`m = max_c σ(z_c)`, then a top-k), gathers their 80 scores and keeps
the 1000 largest of those 80000 (a second top-k; ties broken by lower index in both).

`research/qnative/passes.py` rewrites this without changing a single output bit:

* `commute_sigmoid_head`: `σ` is applied after the class max and after the gather, so the 8400 × 80 sigmoids
  become 8400 row maxima plus 1000 × 80 sigmoids. The fp32 `σ` is **not** monotone: an exhaustive walk over all
  4,278,190,080 finite floats (research/kernels/sig_mono.c, sig_inv.c) finds 890 inversions `x < y`,
  `σ y < σ x`, and every one of them has `x = pred y` (adjacent floats) with `y ∈ [2⁻⁵, 2⁻²)`. The kernel
  `pt2n_sigmax_rows` therefore returns `σ(z*)` for the row maximum `z*`, or `max(σ z*, σ(pred z*))` when
  `z* ∈ [2⁻⁵, 2⁻²)` and `pred z*` occurs in the row. `sup_image_inversions` proves this is the exact maximum
  of `σ` over the row, for any function whose inversions are of that kind.
* `fuse_head_topk`: one parallel pass gathers the rows, applies `σ` and keeps only the values `≥ τ = tv[K₂-1]`,
  the K₂-th largest anchor maximum; the final top-k runs on those candidates. `topk_filter` proves that the top-K
  (larger value first, ties by lower index) of the candidates is the top-K of all values whenever at least K
  values are `≥ τ`, and `row_witness_card` that there are: each of the first K₂ gathered rows contains its own
  maximum `tv[r] ≥ τ` (the class maximum is attained, `Finset.exists_mem_eq_sup'`).

The candidates are compacted in increasing index order, so the kernel's tie-break by candidate position is the
tie-break by original index used here. That the top-k kernel itself implements this specification, and the
fp32 behaviour of `σ`, are outside the model (the latter is certified exhaustively, as above).
-/

open Finset

namespace Head

/-! ## The class maximum through a function with adjacent inversions -/

/-- **Maximum of `s` over a finite set whose largest element is `z*`.** If every inversion of `s`
(`x < y`, `s y < s x`) has `y ∈ R` and `x = p y`, then `max_{z ∈ Z} s z` is `max (s z*) (s (p z*))` when
`z* ∈ R` and `p z* ∈ Z`, and `s z*` otherwise. With `s` the fp32 sigmoid, `p` the previous float and
`R = [2⁻⁵, 2⁻²)` this is what `pt2n_sigmax_rows` computes. -/
theorem sup_image_inversions {α β : Type*} [LinearOrder α] [LinearOrder β] (s : α → β) (p : α → α)
    (R : Set α) [DecidablePred (· ∈ R)] (hinv : ∀ x y, x < y → s y < s x → y ∈ R ∧ x = p y)
    (Z : Finset α) (hZ : Z.Nonempty) :
    Z.sup' hZ s = if Z.max' hZ ∈ R ∧ p (Z.max' hZ) ∈ Z then max (s (Z.max' hZ)) (s (p (Z.max' hZ)))
      else s (Z.max' hZ) := by
  set m := Z.max' hZ with hm
  have hmZ : m ∈ Z := Z.max'_mem hZ
  apply le_antisymm
  · refine Finset.sup'_le hZ s fun z hz => ?_
    have hzm : z ≤ m := Z.le_max' z hz
    rcases hzm.lt_or_eq with hlt | heq
    · by_cases hs : s m < s z
      · obtain ⟨hR, hp⟩ := hinv z m hlt hs
        have hc : m ∈ R ∧ p m ∈ Z := ⟨hR, hp ▸ hz⟩
        rw [ite_eq_left_of_eq_true _ _ (eq_true hc), ← hp]
        exact le_max_right _ _
      · replace hs := not_lt.1 hs
        split_ifs
        · exact hs.trans (le_max_left _ _)
        · exact hs
    · subst heq
      split_ifs
      · exact le_max_left _ _
      · exact le_rfl
  · split_ifs with hc
    · exact max_le (Finset.le_sup' s hmZ) (Finset.le_sup' s hc.2)
    · exact Finset.le_sup' s hmZ

/-! ## Top-k after a threshold filter -/

/-- The top-`K` of `S` under a key: the elements with fewer than `K` elements of strictly smaller key.
For an injective key (as `hkey` below) these are the `K` first elements in key order. -/
def topKBy {ι γ : Type*} [LinearOrder γ] (key : ι → γ) (S : Finset ι) (K : ℕ) : Finset ι :=
  S.filter fun i => (S.filter fun j => key j < key i).card < K

/-- **The top-K of a lower part.** If `C ⊆ S` contains, with each of its elements, every element of `S` of
smaller or equal key, and has at least `K` elements, then the top-K of `S` is the top-K of `C`. -/
theorem topKBy_lower {ι γ : Type*} [LinearOrder γ] (key : ι → γ) (S C : Finset ι) (K : ℕ)
    (hCS : C ⊆ S) (hlow : ∀ i ∈ C, ∀ j ∈ S, key j ≤ key i → j ∈ C) (hK : K ≤ C.card) :
    topKBy key S K = topKBy key C K := by
  classical
  ext i
  simp only [topKBy, Finset.mem_filter]
  constructor
  · rintro ⟨hiS, hr⟩
    have hiC : i ∈ C := by
      by_contra hiC
      have hsub : C ⊆ S.filter fun j => key j < key i := by
        intro c hc
        refine Finset.mem_filter.2 ⟨hCS hc, ?_⟩
        by_contra hle
        exact hiC (hlow c hc i hiS (not_lt.1 hle))
      exact absurd (hK.trans (Finset.card_le_card hsub)) (not_le.2 hr)
    refine ⟨hiC, lt_of_le_of_lt (Finset.card_le_card ?_) hr⟩
    exact Finset.filter_subset_filter _ hCS
  · rintro ⟨hiC, hr⟩
    refine ⟨hCS hiC, ?_⟩
    have heq : (S.filter fun j => key j < key i) = C.filter fun j => key j < key i := by
      ext j
      simp only [Finset.mem_filter]
      exact ⟨fun ⟨hj, hlt⟩ => ⟨hlow i hiC j hj hlt.le, hlt⟩, fun ⟨hj, hlt⟩ => ⟨hCS hj, hlt⟩⟩
    rw [heq]
    exact hr

/-- The kernels' order: larger value first, ties by lower index. -/
def hkey {ι β : Type*} (v : ι → β) (i : ι) : βᵒᵈ ×ₗ ι := toLex (OrderDual.toDual (v i), i)

theorem hkey_le {ι β : Type*} [LinearOrder ι] [LinearOrder β] (v : ι → β) {i j : ι}
    (h : hkey v j ≤ hkey v i) : v i ≤ v j := by
  unfold hkey at h
  rcases Prod.Lex.toLex_le_toLex.1 h with h1 | ⟨h1, -⟩
  · exact (OrderDual.toDual_lt_toDual.1 h1).le
  · exact (OrderDual.toDual_inj.1 h1).ge

theorem hkey_injective {ι β : Type*} (v : ι → β) : Function.Injective (hkey v) := by
  intro i j h
  have := congrArg (fun x => (ofLex x).2) h
  simpa [hkey] using this

/-- **Threshold filter (exact).** If at least `K` values are `≥ τ`, the top-K of all values (larger first, ties
by lower index) is the top-K of the values `≥ τ`. -/
theorem topk_filter {ι β : Type*} [LinearOrder ι] [LinearOrder β] (v : ι → β) (S : Finset ι) (τ : β) (K : ℕ)
    (hK : K ≤ (S.filter fun i => τ ≤ v i).card) :
    topKBy (hkey v) S K = topKBy (hkey v) (S.filter fun i => τ ≤ v i) K := by
  refine topKBy_lower (hkey v) S _ K (Finset.filter_subset _ _) ?_ hK
  intro i hi j hj hle
  have hi' := (Finset.mem_filter.1 hi).2
  exact Finset.mem_filter.2 ⟨hj, hi'.trans (hkey_le v hle)⟩

/-- **Enough candidates.** The gathered values sit at flat index `r·L + c` (row `r < K₁`, class `c < L`). If row
`r` attains the anchor maximum `tv r` and `τ ≤ tv r` for the first `K₂` rows (`τ = tv (K₂-1)`, `tv` sorted
descending), at least `K₂` values are `≥ τ`. -/
theorem row_witness_card {β : Type*} [LinearOrder β] (v : ℕ → β) (K₁ L K₂ : ℕ) (hK : K₂ ≤ K₁) (tv : ℕ → β)
    (τ : β) (hatt : ∀ r < K₁, ∃ c < L, v (r * L + c) = tv r) (hτ : ∀ r < K₂, τ ≤ tv r) :
    K₂ ≤ ((Finset.range (K₁ * L)).filter fun i => τ ≤ v i).card := by
  classical
  choose! c hcL hcv using hatt
  have hmaps : Set.MapsTo (fun r => r * L + c r) (Finset.range K₂ : Set ℕ)
      ((Finset.range (K₁ * L)).filter fun i => τ ≤ v i : Finset ℕ) := by
    intro r hr
    have hr' : r < K₂ := Finset.mem_range.1 hr
    have hr1 : r < K₁ := lt_of_lt_of_le hr' hK
    simp only [Finset.coe_filter, Finset.mem_range]
    refine ⟨?_, ?_⟩
    · have h1 : r * L + c r < r * L + L := by have := hcL r hr1; omega
      have h2 : r * L + L ≤ K₁ * L := by
        rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right L hr1
      omega
    · rw [hcv r hr1]; exact hτ r hr'
  have hinj : Set.InjOn (fun r => r * L + c r) (Finset.range K₂ : Set ℕ) := by
    intro r hr r' hr' h
    have hr1 : r < K₁ := lt_of_lt_of_le (Finset.mem_range.1 hr) hK
    have hr1' : r' < K₁ := lt_of_lt_of_le (Finset.mem_range.1 hr') hK
    have hL : 0 < L := lt_of_le_of_lt (Nat.zero_le _) (hcL r hr1)
    have e1 : (r * L + c r) / L = r := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hL, Nat.div_eq_of_lt (hcL r hr1), Nat.zero_add]
    have e2 : (r' * L + c r') / L = r' := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ hL, Nat.div_eq_of_lt (hcL r' hr1'), Nat.zero_add]
    have h' : r * L + c r = r' * L + c r' := h
    rw [← e1, ← e2, h']
  have := Finset.card_le_card_of_injOn _ hmaps hinj
  simpa using this

/-- **The fused head top-k is exact.** Under the hypotheses of `row_witness_card`, the top-`K₂` of all `K₁·L`
gathered values equals the top-`K₂` of the candidates `≥ τ` that `pt2n_head_gsig_filter` keeps. -/
theorem head_topk_exact {β : Type*} [LinearOrder β] (v : ℕ → β) (K₁ L K₂ : ℕ) (hK : K₂ ≤ K₁) (tv : ℕ → β)
    (τ : β) (hatt : ∀ r < K₁, ∃ c < L, v (r * L + c) = tv r) (hτ : ∀ r < K₂, τ ≤ tv r) :
    topKBy (hkey v) (Finset.range (K₁ * L)) K₂ =
      topKBy (hkey v) ((Finset.range (K₁ * L)).filter fun i => τ ≤ v i) K₂ :=
  topk_filter v _ τ K₂ (row_witness_card v K₁ L K₂ hK tv τ hatt hτ)

/-! ## The logit cut-off of the fused filter

`pt2n_head_gsig_filter` first keeps the logits `z` with `¬ (z < zlo)` and evaluates `σ` only on those, then keeps
`τ ≤ σ z`. `zlo = pt2n_sigmoid_lowcut τ` is the least float below `b = 2⁻⁵` with `τ ≤ σ zlo`, found by binary search,
so its predecessor `w` has `σ w < τ`. The fp32 `σ` has no inversion `x < y`, `σ y < σ x` with `y < 2⁻⁵`. -/

/-- No inversion with the larger input below `b` makes `s` monotone below `b`. -/
theorem mono_below_of_inversions {α β : Type*} [LinearOrder α] [LinearOrder β] (s : α → β) (b : α)
    (hinv : ∀ x y, x < y → s y < s x → b ≤ y) : ∀ x y, x ≤ y → y < b → s x ≤ s y := by
  intro x y hxy hyb
  rcases hxy.lt_or_eq with hlt | rfl
  · by_contra h
    exact absurd (hinv x y hlt (not_le.1 h)) (not_le.2 hyb)
  · exact le_rfl

/-- **Cut-off superset.** With `s` monotone below `b`, `zlo ≤ b`, `w` the predecessor of `zlo` and `s w < τ`, every
`z` with `τ ≤ s z` has `zlo ≤ z`. -/
theorem prefilter_superset {α β : Type*} [LinearOrder α] [LinearOrder β] (s : α → β) (b zlo w : α) (τ : β)
    (hmono : ∀ x y, x ≤ y → y < b → s x ≤ s y) (hzb : zlo ≤ b) (hw : w < zlo)
    (hpred : ∀ z, z < zlo → z ≤ w) (hsw : s w < τ) (z : α) (hz : τ ≤ s z) : zlo ≤ z := by
  by_contra h
  have h2 : s z ≤ s w := hmono z w (hpred z (not_le.1 h)) (lt_of_lt_of_le hw hzb)
  exact absurd (lt_of_le_of_lt h2 hsw) (not_lt.2 hz)

/-- **The two-pass filter is the exact filter.** Keeping `zlo ≤ z` and then `τ ≤ s z` selects exactly the indices
with `τ ≤ s z`, when the cut-off is a superset as in `prefilter_superset`. -/
theorem two_pass_filter {ι α β : Type*} [LinearOrder α] [LinearOrder β] (S : Finset ι) (x : ι → α) (s : α → β)
    (zlo : α) (τ : β) (hsup : ∀ z, τ ≤ s z → zlo ≤ z) :
    ((S.filter fun i => zlo ≤ x i).filter fun i => τ ≤ s (x i)) = S.filter fun i => τ ≤ s (x i) := by
  ext i
  simp only [Finset.mem_filter]
  exact ⟨fun ⟨⟨hi, _⟩, h⟩ => ⟨hi, h⟩, fun ⟨hi, h⟩ => ⟨⟨hi, hsup _ h⟩, h⟩⟩

/-- The anchor maximum of a row is attained in the row (so `hatt` holds for `tv r = max_c v (r·L + c)`). -/
theorem row_max_attained {β : Type*} [LinearOrder β] (v : ℕ → β) (L r : ℕ) (hL : (Finset.range L).Nonempty) :
    ∃ c < L, v (r * L + c) = (Finset.range L).sup' hL fun c => v (r * L + c) := by
  obtain ⟨c, hc, h⟩ := Finset.exists_mem_eq_sup' hL fun c => v (r * L + c)
  exact ⟨c, Finset.mem_range.1 hc, h.symm⟩

end Head
