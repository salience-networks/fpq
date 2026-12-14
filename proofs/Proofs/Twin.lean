import Mathlib

/-!
# The transposed twin (round 15)

A portrait photo letterboxed into the square input has its padding in columns, which the band reuse (`Band.lean`)
does not skip. Transposed, the padding becomes rows. The *twin* runs on the transposed image with every spatial
kernel transposed and the box regression channels `(l, t, r, b)` permuted to `(t, l, b, r)`; its detections are the
original's with `x` and `y` exchanged. This file proves that in real arithmetic, layer by layer:

* `conv_twin`: a `k × k` convolution (stride `s`, padding `p`, any channels and groups folded into the kernel) with
  the transposed kernel, on the transposed input, gives the transposed output.
* `pix_twin`, `pix₂_twin`: per-pixel maps (activations, the per-pixel quantization grid and codes, residual
  additions, channel concatenation) commute with the transpose.
* `up_twin`, `maxpool_twin`: nearest upsampling and `k × k` max pooling (`sup'_swap`).
* `attn_perm`, `attnQK_perm`: softmax attention over tokens is equivariant under any permutation of the tokens,
  here the transpose of the token grid (`Equiv.prodComm`).
* `Commutes.comp`, `Commutes.pair`: layers that commute with the transpose compose (chains and two-branch joins).
* `decode_twin`: with the anchor's coordinates exchanged (the twin's anchor at row `i`, column `j` is the
  original's at row `j`, column `i`, with `x` and `y` exchanged) and the distances permuted, the decoded box is the
  original box with `x` and `y` exchanged.
* `detections_twin`: the twin's detections, as a multiset over anchors, are the original's with `x`, `y` exchanged;
  so the scores the top-k selects from are the same (only the order among equal scores can differ).

The int8 engine is not covered as a bit-for-bit statement: its re-grid tiles, row windows and Winograd row pairs
group pixels along rows, so the twin's rounding differs. The twin's int8 weights are the original's codes,
transposed, with the same per-channel scales.
-/

namespace Twin

open Finset

/-- A tensor with channels `C`: channel → row → column → value, defined on all of `ℤ × ℤ` (positions outside the
image hold the padding value). -/
abbrev Img (C α : Type*) := C → ℤ → ℤ → α

/-- Transpose every channel. -/
def tr {C α : Type*} (X : Img C α) : Img C α := fun c i j => X c j i

@[simp] theorem tr_apply {C α : Type*} (X : Img C α) (c : C) (i j : ℤ) : tr X c i j = X c j i := rfl

theorem tr_tr {C α : Type*} (X : Img C α) : tr (tr X) = X := rfl

/-- The layer `f` commutes with the transpose. -/
def Commutes {C D α β : Type*} (f : Img C α → Img D β) : Prop := ∀ X, f (tr X) = tr (f X)

/-- Stacked layers that commute with the transpose commute with it. -/
theorem Commutes.comp {C D E α β γ : Type*} {f : Img C α → Img D β} {g : Img D β → Img E γ}
    (hf : Commutes f) (hg : Commutes g) : Commutes (g ∘ f) := by
  intro X
  show g (f (tr X)) = tr (g (f X))
  rw [hf X, hg (f X)]

/-- A two-input layer commutes with the transpose. -/
def Commutes₂ {C C' D α α' β : Type*} (h : Img C α → Img C' α' → Img D β) : Prop :=
  ∀ X Y, h (tr X) (tr Y) = tr (h X Y)

/-- Two branches joined by a two-input layer (a residual addition, a concatenation). -/
theorem Commutes.pair {B C C' D α α' β γ : Type*} {f : Img B γ → Img C α} {g : Img B γ → Img C' α'}
    {h : Img C α → Img C' α' → Img D β} (hf : Commutes f) (hg : Commutes g) (hh : Commutes₂ h) :
    Commutes fun X => h (f X) (g X) := by
  intro X
  show h (f (tr X)) (g (tr X)) = tr (h (f X) (g X))
  rw [hf X, hg X, hh]

section conv

variable {R : Type*} [CommSemiring R]

/-- A `k × k` convolution with stride `s` and padding `p` (`X` holds the padding value outside the image).
Grouped and depthwise convolutions are the case of a kernel that is zero across groups. -/
def conv {C D : Type*} [Fintype C] (K : D → C → ℕ → ℕ → R) (bias : D → R) (k : ℕ) (s p : ℤ)
    (X : Img C R) : Img D R :=
  fun d i j => bias d + ∑ c, ∑ a ∈ range k, ∑ e ∈ range k, K d c a e * X c (s * i + a - p) (s * j + e - p)

/-- The kernel with its two spatial axes exchanged. -/
def trK {C D : Type*} (K : D → C → ℕ → ℕ → R) : D → C → ℕ → ℕ → R := fun d c a e => K d c e a

/-- The transposed kernel on the transposed input gives the transposed output. -/
theorem conv_twin {C D : Type*} [Fintype C] (K : D → C → ℕ → ℕ → R) (bias : D → R) (k : ℕ) (s p : ℤ)
    (X : Img C R) : conv (trK K) bias k s p (tr X) = tr (conv K bias k s p X) := by
  funext d i j
  simp only [conv, trK, tr_apply]
  congr 1
  refine Finset.sum_congr rfl fun c _ => ?_
  exact Finset.sum_comm

end conv

/-- A per-pixel map: each output pixel is a function of the input pixel's channel vector. -/
def pix {C D α β : Type*} (g : (C → α) → D → β) (X : Img C α) : Img D β :=
  fun d i j => g (fun c => X c i j) d

theorem pix_twin {C D α β : Type*} (g : (C → α) → D → β) : Commutes (pix g) := fun _ => rfl

/-- A per-pixel map of two inputs: a residual addition, a channel concatenation (`Sum.elim`). -/
def pix₂ {C C' D α α' β : Type*} (g : (C → α) → (C' → α') → D → β) (X : Img C α) (Y : Img C' α') :
    Img D β :=
  fun d i j => g (fun c => X c i j) (fun c => Y c i j) d

theorem pix₂_twin {C C' D α α' β : Type*} (g : (C → α) → (C' → α') → D → β) : Commutes₂ (pix₂ g) :=
  fun _ _ => rfl

/-- Nearest upsampling by an integer factor `m`. -/
def up {C α : Type*} (m : ℤ) (X : Img C α) : Img C α := fun c i j => X c (i / m) (j / m)

theorem up_twin {C α : Type*} (m : ℤ) : Commutes (up (C := C) (α := α) m) := fun _ => rfl

/-- The maximum over a rectangle does not depend on the order of the two axes. -/
theorem sup'_swap {ι α : Type*} [SemilatticeSup α] {s t : Finset ι} (hs : s.Nonempty) (ht : t.Nonempty)
    (f : ι → ι → α) :
    (s.sup' hs fun a => t.sup' ht fun e => f a e) = t.sup' ht fun e => s.sup' hs fun a => f a e := by
  apply le_antisymm
  · refine Finset.sup'_le _ _ fun a ha => Finset.sup'_le _ _ fun e he => ?_
    exact (Finset.le_sup' (fun a => f a e) ha).trans (Finset.le_sup' (fun e => s.sup' hs fun a => f a e) he)
  · refine Finset.sup'_le _ _ fun e he => Finset.sup'_le _ _ fun a ha => ?_
    exact (Finset.le_sup' (fun e => f a e) he).trans (Finset.le_sup' (fun a => t.sup' ht fun e => f a e) ha)

/-- `k × k` max pooling with stride `s` and padding `p` (`X` holds the padding value outside the image). -/
def maxpool {C α : Type*} [SemilatticeSup α] (k : ℕ) (hk : 0 < k) (s p : ℤ) (X : Img C α) : Img C α :=
  fun c i j => (range k).sup' (nonempty_range_iff.2 hk.ne') fun a =>
    (range k).sup' (nonempty_range_iff.2 hk.ne') fun e => X c (s * i + a - p) (s * j + e - p)

theorem maxpool_twin {C α : Type*} [SemilatticeSup α] (k : ℕ) (hk : 0 < k) (s p : ℤ) :
    Commutes (maxpool (C := C) (α := α) k hk s p) := by
  intro X
  funext c i j
  simp only [maxpool, tr_apply]
  exact sup'_swap _ _ _

section attention

/-- Softmax attention over a finite set of tokens (real arithmetic): the output at token `t` is the average of
the values, weighted by `exp (score t u)`. -/
noncomputable def attn {T V : Type*} [Fintype T] [AddCommGroup V] [Module ℝ V] (score : T → T → ℝ) (v : T → V)
    (t : T) : V :=
  (∑ u, Real.exp (score t u))⁻¹ • ∑ u, Real.exp (score t u) • v u

/-- Permuting the tokens permutes the output. -/
theorem attn_perm {T V : Type*} [Fintype T] [AddCommGroup V] [Module ℝ V] (σ : T ≃ T) (score : T → T → ℝ)
    (v : T → V) (t : T) :
    attn (fun t u => score (σ t) (σ u)) (fun u => v (σ u)) t = attn score v (σ t) := by
  have h1 : ∑ u, Real.exp (score (σ t) (σ u)) = ∑ u, Real.exp (score (σ t) u) :=
    Equiv.sum_comp σ fun u => Real.exp (score (σ t) u)
  have h2 : ∑ u, Real.exp (score (σ t) (σ u)) • v (σ u) = ∑ u, Real.exp (score (σ t) u) • v u :=
    Equiv.sum_comp σ fun u => Real.exp (score (σ t) u) • v u
  simp only [attn, h1, h2]

/-- Attention with scores `dot (q t) (k u)` from per-token queries and keys. -/
noncomputable def attnQK {T E V : Type*} [Fintype T] [AddCommGroup V] [Module ℝ V] (q k : T → E)
    (dot : E → E → ℝ) (v : T → V) (t : T) : V :=
  attn (fun t u => dot (q t) (k u)) v t

/-- The twin's tokens are the original's in transposed order (`σ = Equiv.prodComm` on the token grid), so its
attention output at a token is the original's at the transposed token. -/
theorem attnQK_perm {T E V : Type*} [Fintype T] [AddCommGroup V] [Module ℝ V] (σ : T ≃ T) (q k : T → E)
    (dot : E → E → ℝ) (v : T → V) (t : T) :
    attnQK (q ∘ σ) (k ∘ σ) dot (v ∘ σ) t = attnQK q k dot v (σ t) :=
  attn_perm σ (fun t u => dot (q t) (k u)) v t

/-- On an `n × n` grid of tokens the transpose is a permutation. -/
theorem grid_transpose (n : ℕ) (i j : Fin n) : Equiv.prodComm (Fin n) (Fin n) (i, j) = (j, i) := rfl

end attention

section boxes

variable {R : Type*} [Ring R]

/-- The box `(x1, y1, x2, y2)` of an anchor `(ax, ay)` with distances `(l, t, r, b)`, scaled by the stride. -/
def decode (st ax ay l t r b : R) : R × R × R × R := (st * (ax - l), st * (ay - t), st * (ax + r), st * (ay + b))

/-- Exchange `x` and `y` in a box. -/
def swapXY {S : Type*} (x : S × S × S × S) : S × S × S × S := (x.2.1, x.1, x.2.2.2, x.2.2.1)

/-- The twin's anchor has `x` and `y` exchanged and its distances are `(t, l, b, r)` (the permuted box channels):
its box is the original box with `x` and `y` exchanged. -/
theorem decode_twin (st ax ay l t r b : R) : decode st ay ax t l b r = swapXY (decode st ax ay l t r b) := rfl

end boxes

/-- The twin's detections over its anchors (`det' = swapXY ∘ det ∘ σ` for the anchor permutation `σ`) are, as a
multiset, the original's with the boxes swapped back: the top-k selects among the same scores. -/
theorem detections_twin {T β γ : Type*} [Fintype T] (σ : T ≃ T) (det : T → β) (sw : β → γ) :
    (Finset.univ.val.map fun t => sw (det (σ t))) = (Finset.univ.val.map det).map sw := by
  have h : Finset.univ.val.map σ = Finset.univ.val := by
    simp
  calc Multiset.map (fun t => sw (det (σ t))) Finset.univ.val
      = Multiset.map (fun t => sw (det t)) (Multiset.map σ Finset.univ.val) := by
        rw [Multiset.map_map]; rfl
    _ = Multiset.map (fun t => sw (det t)) Finset.univ.val := by rw [h]
    _ = Multiset.map sw (Multiset.map det Finset.univ.val) := by rw [Multiset.map_map]; rfl

end Twin
