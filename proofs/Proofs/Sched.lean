import Mathlib

/-!
# Task partition of the int8 layers (round 14)

`research/qnative/runtime/q8_kernels.h` (`q8_share`, `Q8_TASK_SPAN`): with equal shares, task `k` of `n` covers the
units (tiles, rows or tile pairs) `[L + k S / n, L + (k + 1) S / n)` of a layer's span of `S` units. Offsets from
`L` are `lo S n k = k S / n`.

* `lo_mono`, `lo_zero`, `lo_last`: the bounds rise from `0` to `S`, so consecutive tasks meet without gap or overlap;
* `unique_task`: every unit of the span belongs to exactly one task. Each unit's outputs are computed by one task with
  the same code whatever the split, which is why the outputs do not depend on `n` or the thread count;
* `share_len`: each task holds `⌊S/n⌋` or `⌊S/n⌋ + 1` units;
* `band_lo`, `band_len`: when `n = m T` (the planners round `n` up to a multiple of the thread count `T`), the home
  band of thread `i`, tasks `[i m, (i + 1) m)` in the runtime's banded scheduler, covers units
  `[i S / T, (i + 1) S / T)`: `⌊S/T⌋` or `⌊S/T⌋ + 1` units, whatever `m`. Every thread starts with the same work up
  to one unit.
-/

namespace Sched

/-- first unit (offset from the span's start) of task `k` of `n` over a span of `S` units -/
def lo (S n k : ℕ) : ℕ := k * S / n

theorem lo_mono (S n : ℕ) {k k' : ℕ} (h : k ≤ k') : lo S n k ≤ lo S n k' :=
  Nat.div_le_div_right (Nat.mul_le_mul_right S h)

theorem lo_zero (S n : ℕ) : lo S n 0 = 0 := by simp [lo]

theorem lo_last (S n : ℕ) (hn : 0 < n) : lo S n n = S := by
  simp only [lo]
  exact Nat.mul_div_cancel_left S hn

/-- every unit `u < S` lies in exactly one task's range `[lo k, lo (k + 1))`, `k < n` -/
theorem unique_task (S n : ℕ) (hn : 0 < n) (u : ℕ) (hu : u < S) :
    ∃! k, k < n ∧ lo S n k ≤ u ∧ u < lo S n (k + 1) := by
  have hex : ∃ j, u < lo S n (j + 1) := ⟨n - 1, by rw [Nat.sub_add_cancel hn, lo_last S n hn]; exact hu⟩
  classical
  refine ⟨Nat.find hex, ⟨?_, ?_, Nat.find_spec hex⟩, ?_⟩
  · -- the least such task is at most n - 1
    have h1 : Nat.find hex ≤ n - 1 :=
      Nat.find_min' hex (by rw [Nat.sub_add_cancel hn, lo_last S n hn]; exact hu)
    omega
  · -- its start is at most u: for k = 0 it is 0, otherwise task k - 1 does not contain u past its end
    rcases Nat.eq_zero_or_pos (Nat.find hex) with h0 | hpos
    · rw [h0, lo_zero]; exact Nat.zero_le u
    · have hmin := Nat.find_min hex (show Nat.find hex - 1 < Nat.find hex by omega)
      rw [Nat.sub_add_cancel hpos] at hmin
      exact Nat.le_of_not_lt hmin
  · -- any task holding u is that one: the bounds are monotone
    rintro k ⟨_, hk1, hk2⟩
    have hf := Nat.find_spec hex
    have hle : Nat.find hex ≤ k := Nat.find_min' hex hk2
    by_contra hne
    have hlt : Nat.find hex + 1 ≤ k := by omega
    have := lo_mono S n hlt
    omega

/-- a task holds `⌊S/n⌋` or `⌊S/n⌋ + 1` units -/
theorem share_len (S n k : ℕ) (hn : 0 < n) :
    S / n ≤ lo S n (k + 1) - lo S n k ∧ lo S n (k + 1) - lo S n k ≤ S / n + 1 := by
  simp only [lo]
  have e : (k + 1) * S = k * S + S := by ring
  rw [e, Nat.add_div hn]
  generalize k * S / n = a
  generalize S / n = b
  split_ifs <;> omega

/-- with `n = m T` tasks, thread `i`'s home band starts at unit `i S / T`, whatever `m` -/
theorem band_lo (S T m i : ℕ) (hm : 0 < m) : lo S (m * T) (i * m) = i * S / T := by
  simp only [lo]
  have e : i * m * S = m * (i * S) := by ring
  rw [e]
  exact Nat.mul_div_mul_left (i * S) T hm

/-- with `n = m T` tasks, every thread's home band holds `⌊S/T⌋` or `⌊S/T⌋ + 1` units -/
theorem band_len (S T m i : ℕ) (hT : 0 < T) (hm : 0 < m) :
    S / T ≤ lo S (m * T) ((i + 1) * m) - lo S (m * T) (i * m) ∧
      lo S (m * T) ((i + 1) * m) - lo S (m * T) (i * m) ≤ S / T + 1 := by
  rw [band_lo S T m i hm, band_lo S T m (i + 1) hm]
  have h := share_len S T i hT
  simpa only [lo] using h

end Sched
