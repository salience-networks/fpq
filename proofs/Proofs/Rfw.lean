import Mathlib
import Proofs.QOnce

/-!
# Receptive-field row windows (RFW)

A tensor read by a 3×3 convolution is stored by its producer as *windows*: for every input row and every
consumer output tile, the input pixels that the tile's kernel row reads (the tile's 6 pixels and a halo of
one pixel on each side at stride 1), coded on one floor-pinned grid per window,
`x̂ = L + D_w·U`, `D_w = (max(max_window y, 0) − L)/255`. A halo pixel is coded once per window it belongs to.
The consumer reads the windows directly, with no re-grid: it accumulates each kernel row exactly in int32
on its own window grid and combines the three rows with their own steps (split-K by kernel row).

* `window_code_err`: every value is coded within half its window's step, as a u8 (single rounding).
* `window_pad_code`: padding columns get a u8 code for `0` within half a window step.
* `window_le_tile`: a window's step is never coarser than the step of any receptive field containing it,
  in particular the current tile step `D_T`.
* `rfw_kxk_error`: the consumer's output is within `|sw|·Σ_r (D_w r/2)·Σ|w|` of the exact output, while
  `QOnce.kxk_error` gives `(D_T + 255·D_T/2^15)·|sw|·Σ|w|` for the re-grid (`rfw_tap_bound_half`).
-/

open Finset

namespace Rfw

/-- The floor-pinned step of a group of values. -/
noncomputable def step {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (y : ι → ℝ) (L : ℝ) : ℝ :=
  (max (s.sup' hs y) 0 - L) / 255

theorem step_ge {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (y : ι → ℝ) (L : ℝ) :
    -L / 255 ≤ step s hs y L := by
  unfold step
  have : (0 : ℝ) ≤ max (s.sup' hs y) 0 := le_max_right _ _
  linarith [div_le_div_of_nonneg_right (show -L ≤ max (s.sup' hs y) 0 - L by linarith)
    (by norm_num : (0 : ℝ) ≤ 255)]

theorem step_pos {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (y : ι → ℝ) (L : ℝ) (hL : L < 0) :
    0 < step s hs y L :=
  lt_of_lt_of_le (by linarith) (step_ge s hs y L)

/-- **Producer, one rounding.** Every value of a window (pixels × channels) whose values are at least the
floor `L` gets a u8 code within half the window's step. -/
theorem window_code_err {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (y : ι → ℝ) (L : ℝ) (hL : L < 0)
    (hLy : ∀ i ∈ s, L ≤ y i) (n : ι → ℤ)
    (hn : ∀ i ∈ s, |(y i - L) / step s hs y L - n i| ≤ 1 / 2) :
    ∀ i ∈ s, |L + step s hs y L * ((Q8.clamp8 (n i) : ℤ) : ℝ) - y i| ≤ step s hs y L / 2 := by
  intro i hi
  have hm : y i ≤ max (s.sup' hs y) 0 := (Finset.le_sup' y hi).trans (le_max_left _ _)
  have hLm : L < max (s.sup' hs y) 0 := lt_of_lt_of_le hL (le_max_right _ _)
  exact QOnce.floor_grid_err L (max (s.sup' hs y) 0) (y i) (step s hs y L) (n i) rfl hLm (hLy i hi) hm
    (hn i hi)

/-- **Padding columns** (the halo beyond the image edge) are coded as `0` on the window's own grid. -/
theorem window_pad_code {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (y : ι → ℝ) (L : ℝ) (hL : L < 0)
    (n : ℤ) (hn : |-L / step s hs y L - n| ≤ 1 / 2) :
    0 ≤ n ∧ n ≤ 255 ∧ |L + step s hs y L * n| ≤ step s hs y L / 2 :=
  QOnce.pad_code L (step s hs y L) n hL (step_ge s hs y L) hn

/-- **A window is never coarser than the tile.** The current consumer re-grids its whole receptive field
`r` to one tile step; a window `w ⊆ r` has a step no larger. -/
theorem window_le_tile {ι : Type*} (w r : Finset ι) (hwr : w ⊆ r) (hw : w.Nonempty) (y : ι → ℝ) (L : ℝ) :
    step w hw y L ≤ step r (hw.mono hwr) y L := by
  unfold step
  have h1 : w.sup' hw y ≤ r.sup' (hw.mono hwr) y := Finset.sup'_mono y hwr hw
  have h2 : max (w.sup' hw y) 0 ≤ max (r.sup' (hw.mono hwr) y) 0 := max_le_max h1 le_rfl
  exact div_le_div_of_nonneg_right (by linarith) (by norm_num)

/-- **The consumer.** Kernel row `r` reads one window, coded on its step `Dw r` with per-tap error at most
`Dw r / 2` (`window_code_err`, `window_pad_code`); each row is accumulated exactly in int32 and the rows are
combined with their own steps. The output is within `|sw|·Σ_r (Dw r / 2)·Σ_k |wq r k|` of the exact
output. (Kernel rows entirely in padding are skipped and their floor terms dropped from the bias,
`QOnce.pad_bias_split`; the theorem then applies to the remaining rows.) -/
theorem rfw_kxk_error {S : ℕ} (K : Fin S → ℕ) (hK : ∀ r, K r ≤ 65793) (x : ∀ r, Fin (K r) → ℝ)
    (c wq : ∀ r, Fin (K r) → ℤ) (L : ℝ) (Dw : Fin S → ℝ) (sw b : ℝ)
    (hc : ∀ r k, 0 ≤ c r k ∧ c r k ≤ 255) (hw : ∀ r k, -128 ≤ wq r k ∧ wq r k ≤ 127)
    (htap : ∀ r k, |L + Dw r * c r k - x r k| ≤ Dw r / 2) :
    |sw * ∑ r, Dw r * ((Wrap.accum 32 0 ((List.finRange (K r)).map fun k => c r k * wq r k) : ℤ) : ℝ) +
        (b + sw * ∑ r, L * ∑ k, (wq r k : ℝ)) - (∑ r, ∑ k, x r k * (sw * wq r k) + b)|
      ≤ |sw| * ∑ r, Dw r / 2 * ∑ k, |(wq r k : ℝ)| := by
  have h := QOnce.splitK_error K hK x (fun r _ => Dw r / 2) c wq (fun _ => L) Dw sw b hc hw htap
  refine h.trans (le_of_eq ?_)
  congr 1
  refine sum_congr rfl fun r _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun k _ => by ring

/-- **Half the re-grid bound.** Per tap, the window bound `Dw/2` is at most half of the re-grid bound
`D_T + 255·D_T/2^15` of `QOnce.kxk_error`, because `Dw ≤ D_T` (`window_le_tile`). -/
theorem rfw_tap_bound_half (Dw DT : ℝ) (h : Dw ≤ DT) (hDT : 0 < DT) :
    Dw / 2 ≤ (DT + 255 * DT / 32768) / 2 := by
  have : 0 ≤ 255 * DT / 32768 := by positivity
  linarith

end Rfw
