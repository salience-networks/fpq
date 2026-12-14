import Mathlib
import Proofs.Band

/-!
# Contract-exact sparse box branch (round 18)

The validator reads the boxes of the visible rows only: the rows with confidence above the threshold among the first
`rows` (ultralytics val: 0.001, max_det 300). The engine evaluates the box branch of each scale (conv1 3×3, conv2
3×3, conv3 1×1) only on masks built from the visible rows' anchor pixels `A` (runtime/q8_sparse.h, q8sp_build); every
other output of those layers keeps stale values. This file proves that the visible boxes are the dense run's.

* `visible_prefix`: with confidences sorted in decreasing order, every row the validator keeps lies in the prefix of
  rows with confidence `≥ thr` that the engine computes (`nv`).
* `sparse_layer`: a layer evaluated on a mask, on an input that is exact on the positions its targets depend on, is
  exact on its targets, whatever the stale values (`Band.DependsOn`).
* `closure`: the conv1 tiles q8sp_build marks (rows `R − 1 … R + 1` and tile columns `t − 1 … t + 1` of each conv2 tile
  `(R, t)`) hold every pixel of the receptive-field windows conv2 reads (columns `6 t − 1 … 6 t + 6`).
* `sparse_box_exact`: the three layers together: conv3's outputs at the anchor pixels are the dense run's.
* `w0_first_col`, `w0_le`, `wend_spec`: the window producer's flush rule for a run of tiles (q8_kxk_body2r,
  q8_rfw_progress): a run starting at tile `a ≥ 1` flushes the windows `w ≥ a / s + 1`, exactly those whose first
  column `6 s w − 1` is computed in the run, and a window that ends at column `6 s w + 5 s + 1 ≤ cd` is flushed.
-/

namespace Sparse

open Band

/-- **The visible rows are a prefix.** `nv` is the first row (below `rows`) whose confidence is not `≥ thr`, or
`rows`. With confidences in decreasing order, every row `j < rows` with confidence `> thr` is below `nv`. -/
theorem visible_prefix {γ : Type*} [LinearOrder γ] (c : ℕ → γ) (hc : Antitone c) (thr : γ) (rows nv : ℕ)
    (hstop : nv < rows → c nv < thr) (j : ℕ) (hj : j < rows) (hv : thr < c j) : j < nv := by
  by_contra h
  have hle : c j ≤ c nv := hc (Nat.le_of_not_lt h)
  exact absurd (hstop (lt_of_le_of_lt (Nat.le_of_not_lt h) hj)) (not_lt.mpr (le_of_lt (lt_of_lt_of_le hv hle)))

variable {P Q : Type*}

/-- **One sparse layer.** A layer `f` computed only at the positions `M` (its output `y'` arbitrary elsewhere), on
an input `x'` that agrees with the dense input `x` on `T'`: if the targets `T` are computed and depend only on `T'`,
the outputs at `T` are the dense ones. -/
theorem sparse_layer {α β : Type*} {f : (P → α) → Q → β} {R : Q → Set P} (hf : DependsOn f R) {x x' : P → α}
    {T' : Set P} (hx : ∀ p ∈ T', x' p = x p) {M T : Set Q} (hTM : T ⊆ M) (hR : ∀ q ∈ T, R q ⊆ T')
    {y' : Q → β} (hy : ∀ q ∈ M, y' q = f x' q) : ∀ q ∈ T, y' q = f x q :=
  fun q hq => (hy q (hTM hq)).trans (hf x' x q fun p hp => hx p (hR q hq hp))

/-- The row tile of pixel `(row, column)`: tiles are 6 pixels of one row. -/
def tile (p : ℤ × ℤ) : ℤ × ℤ := (p.1, p.2 / 6)

/-- Pixel `p` lies in the `H × W` image. -/
def inImg (H W : ℤ) (p : ℤ × ℤ) : Prop := 0 ≤ p.1 ∧ p.1 < H ∧ 0 ≤ p.2 ∧ p.2 < W

/-- The in-image pixels of the receptive-field window of reader tile `t` in row `r` (stride 1: columns
`6 t − 1 … 6 t + 6`, one grid over all of them). -/
def win (H W r t : ℤ) : Set (ℤ × ℤ) := {p | p.1 = r ∧ 6 * t - 1 ≤ p.2 ∧ p.2 ≤ 6 * t + 6 ∧ inImg H W p}

/-- conv2's dependency set on conv1's outputs: the windows of rows `R − 1 … R + 1` of its tile. -/
def R2 (H W : ℤ) (q : ℤ × ℤ) : Set (ℤ × ℤ) := {p | ∃ r, |r - q.1| ≤ 1 ∧ p ∈ win H W r (q.2 / 6)}

/-- q8sp_build's conv2 mask: the tiles of the anchor pixels. -/
def m2 (A : Set (ℤ × ℤ)) : Set (ℤ × ℤ) := tile '' A

/-- q8sp_build's conv1 mask: the tiles of rows `R − 1 … R + 1`, tile columns `t − 1 … t + 1` of each conv2 tile. -/
def m1 (A : Set (ℤ × ℤ)) : Set (ℤ × ℤ) := {u | ∃ v ∈ m2 A, |u.1 - v.1| ≤ 1 ∧ |u.2 - v.2| ≤ 1}

/-- **Closure.** Every pixel conv2 reads for an anchor pixel `q` lies in a tile of the conv1 mask. -/
theorem closure {H W : ℤ} {A : Set (ℤ × ℤ)} {q : ℤ × ℤ} (hq : q ∈ A) :
    R2 H W q ⊆ {p | inImg H W p ∧ tile p ∈ m1 A} := by
  intro p hp
  obtain ⟨r, hr, hp1, hlo, hhi, himg⟩ := hp
  refine ⟨himg, tile q, ⟨q, hq, rfl⟩, ?_, ?_⟩
  · simp only [tile]
    rw [hp1]
    exact hr
  · simp only [tile]
    rw [abs_le]
    constructor <;> omega

/-- **The sparse box branch is exact at the anchors.** conv1 (`f₁`, on the dense neck output `x`) computed on the
in-image pixels of the tiles of `m1 A`, conv2 (`f₂`, reading conv1 through the windows: `DependsOn f₂ (R2 H W)`) on
the tiles of `m2 A`, conv3 (`f₃`, 1×1 on per-pixel grids: each output depends on its own pixel) on any set of pixels
holding `A`: conv3's outputs at every anchor pixel are the dense run's, whatever the stale values elsewhere. -/
theorem sparse_box_exact {X β γ δ : Type*} {H W : ℤ} {A : Set (ℤ × ℤ)}
    (f₁ : X → (ℤ × ℤ) → β) (f₂ : ((ℤ × ℤ) → β) → (ℤ × ℤ) → γ) (f₃ : ((ℤ × ℤ) → γ) → (ℤ × ℤ) → δ)
    (h₂ : DependsOn f₂ (R2 H W)) (h₃ : DependsOn f₃ (fun q => {q}))
    (x : X) (y₁ : (ℤ × ℤ) → β) (y₂ : (ℤ × ℤ) → γ) (y₃ : (ℤ × ℤ) → δ) (M₃ : Set (ℤ × ℤ)) (hM₃ : A ⊆ M₃)
    (e₁ : ∀ p, inImg H W p → tile p ∈ m1 A → y₁ p = f₁ x p)
    (e₂ : ∀ q, tile q ∈ m2 A → y₂ q = f₂ y₁ q)
    (e₃ : ∀ q ∈ M₃, y₃ q = f₃ y₂ q) :
    ∀ q ∈ A, y₃ q = f₃ (f₂ (f₁ x)) q := by
  have h2 : ∀ q ∈ A, y₂ q = f₂ (f₁ x) q := by
    intro q hq
    rw [e₂ q ⟨q, hq, rfl⟩]
    exact h₂ y₁ (f₁ x) q fun p hp => by
      obtain ⟨hi, ht⟩ := closure hq hp
      exact e₁ p hi ht
  intro q hq
  rw [e₃ q (hM₃ hq)]
  exact h₃ y₂ (f₂ (f₁ x)) q fun p hp => by
    rw [Set.mem_singleton_iff.mp hp]
    exact h2 q hq

/-- The window producer's first flushed window for a run starting at tile `a ≥ 1` of a row (stride `s` of the
readers, 1 or 2): every window `w ≥ a / s + 1` starts at a column `6 s w − 1` computed in the run. -/
theorem w0_first_col (s a w : ℤ) (hs : s = 1 ∨ s = 2) (hw : a / s + 1 ≤ w) : 6 * a ≤ 6 * s * w - 1 := by
  rcases hs with rfl | rfl <;> omega

/-- ... and every window whose first column is computed in the run is flushed: `w0` is the least such window. -/
theorem w0_le (s a w : ℤ) (hs : s = 1 ∨ s = 2) (hcol : 6 * a ≤ 6 * s * w - 1) : a / s + 1 ≤ w := by
  rcases hs with rfl | rfl <;> omega

/-- q8_rfw_progress: with the pixels up to column `cd` computed, `wend = q / (6 s) + 1` for `q = cd − (5 s + 1) ≥ 0`;
window `w` is flushed (`w < wend`) exactly when its last column `6 s w + 5 s + 1` is at most `cd`. -/
theorem wend_spec (s cd w : ℤ) (hs : s = 1 ∨ s = 2) (hq : 0 ≤ cd - (5 * s + 1)) :
    w < (cd - (5 * s + 1)) / (6 * s) + 1 ↔ 6 * s * w + 5 * s + 1 ≤ cd := by
  rcases hs with rfl | rfl <;> omega

end Sparse
