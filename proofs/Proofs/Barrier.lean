import Mathlib

/-!
# The 8-bit exactness barrier for fast convolution

**The model.** Activation codes `x ∈ [0, Q]^ι` (integers) and int8 weights `w ∈ [-128, 127]^τ`.
An algorithm forms `R` products `a_k(x) · b_k(w)` and outputs
`y_j = Σ_k λ_jk · a_k(x) · b_k(w) + p_j(x) + q_j(w)`, where:

* each *activation operand* `a_k(x) = Σᵢ c_ki · xᵢ + d_k` is an integer affine form that must fit
  the multiplier's operand register, a window of `B + 1` consecutive integers, for every input in
  the box;
* each *weight operand* `b_k(w)` is any function of the weights, computed offline;
* the recombination coefficients `λ_jk` are fixed numbers, and `p_j`, `q_j` are any terms in the
  activations alone or the weights alone.

The algorithm is *exact* if `y` equals the target bilinear map `Σᵢ Σₜ Φ i j t · xᵢ · wₜ` for every
input in the box and every int8 weight. This is the class of uniform fast algorithms (Winograd /
Toom–Cook, Karatsuba, Strassen, with any offline weight transform). On int8 dot-product hardware
(`vpdpbusd`: u8 × s8 → i32) the operand register is 8 bits (`B = 255`).

**The results.**

* `operand_l1`: an operand that fits for every input has `Q · Σᵢ |c_ki| ≤ B`; with 8-bit codes into
  an 8-bit register it reads a single input.
* `tradeoff`: for a bilinear map with a *witness family* (sets `W i` of (output, weight) pairs on
  which the slice `Φ i` is an identity matrix), `Q · Σᵢ |W i| ≤ B · R`.
* `structured_tradeoff`: for maps `y_j = Σ_{t : rel j t} x_{g j t} · w_t` (convolutions of any
  stride, dilation and channel count; matrix products) the witness count is the number `N` of
  multiplications of the direct algorithm: `Q · N ≤ B · R`.
* `conv1d_direct_optimal`, `conv2d_direct_optimal`: with 8-bit codes into an 8-bit register
  (`Q = B = 255`), `N ≤ R`. The direct algorithm, which FPQ's int8 kernels run, is optimal, and
  halving the multiplication count requires giving up at least one bit of activation precision.

**Outside the model:** operands that are not affine in the codes (residues mod p as in a
number-theoretic transform, or a wide value split into bytes), inexact algorithms, wider multipliers
(int16), and algorithms tailored to particular weight values (skipping zeros, low rank), whose
recombination depends on the weights.
-/

namespace Barrier

open Finset

section Operand

variable {ι : Type*} [Fintype ι]

/-- An integer affine form of inputs in `[0, Q]` that stays within `B + 1` consecutive integers on
the whole box has `Q · ‖c‖₁ ≤ B`. -/
theorem operand_l1 (Q B : ℤ) (hQ : 0 ≤ Q) (c : ι → ℤ) (d lo : ℤ)
    (h : ∀ x : ι → ℤ, (∀ i, 0 ≤ x i ∧ x i ≤ Q) →
      lo ≤ ∑ i, c i * x i + d ∧ ∑ i, c i * x i + d ≤ lo + B) :
    Q * ∑ i, |c i| ≤ B := by
  have hp := h (fun i => if 0 < c i then Q else 0) (fun i => by split_ifs <;> constructor <;> omega)
  have hm := h (fun i => if c i < 0 then Q else 0) (fun i => by split_ifs <;> constructor <;> omega)
  have key : ∑ i, c i * (if 0 < c i then Q else 0) - ∑ i, c i * (if c i < 0 then Q else 0) =
      Q * ∑ i, |c i| := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rcases lt_trichotomy (c i) 0 with h1 | h1 | h1
    · rw [ite_eq_right (by omega), ite_eq_left h1, abs_of_neg h1]; ring
    · simp [h1]
    · rw [ite_eq_left h1, ite_eq_right (by omega), abs_of_pos h1]; ring
  linarith [hp.1, hp.2, hm.1, hm.2]

/-- For an integer vector the size of the support is at most the `ℓ¹` norm. -/
theorem card_support_le (c : ι → ℤ) :
    ((univ.filter fun i => c i ≠ 0).card : ℤ) ≤ ∑ i, |c i| := by
  rw [Finset.card_eq_sum_ones, Nat.cast_sum, Nat.cast_one]
  calc ∑ i ∈ univ.filter (fun i => c i ≠ 0), (1 : ℤ)
      ≤ ∑ i ∈ univ.filter (fun i => c i ≠ 0), |c i| :=
        Finset.sum_le_sum fun i hi => Int.one_le_abs (Finset.mem_filter.mp hi).2
    _ ≤ ∑ i, |c i| :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _) fun i _ _ => abs_nonneg _

end Operand

/-- An int8 weight vector. -/
def Int8 {τ : Type*} (w : τ → ℤ) : Prop := ∀ t, -128 ≤ w t ∧ w t ≤ 127

section Bilinear

variable {ι J τ κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype J] [DecidableEq J]
  [Fintype τ] [DecidableEq τ] [Fintype κ]

omit [DecidableEq ι] [Fintype J] [DecidableEq J] in
/-- The coefficients of an exact algorithm. The mixed second difference at `x ∈ {0, eᵢ}`,
`w ∈ {0, eₜ}` of the target is `Φ i j t`; that of the algorithm is
`Σ_k λ_jk · c_ki · (b_k(eₜ) - b_k(0))` (terms in the activations alone or the weights alone
cancel). -/
theorem coef_of_exact (Q : ℤ) (hQ : 0 < Q) (Φ : ι → J → τ → ℚ) (c : κ → ι → ℤ) (d : κ → ℤ)
    (v : κ → (τ → ℤ) → ℚ) (lam : J → κ → ℚ) (p : J → (ι → ℤ) → ℚ) (q : J → (τ → ℤ) → ℚ)
    (hy : ∀ j (x : ι → ℤ) (w : τ → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ Q) → Int8 w →
      ∑ i, ∑ t, Φ i j t * x i * w t =
        ∑ k, lam j k * ((∑ i, c k i * x i + d k : ℤ) : ℚ) * v k w + p j x + q j w)
    (i : ι) (j : J) (t : τ) :
    Φ i j t = ∑ k, lam j k * (c k i : ℚ) * (v k (Pi.single t 1) - v k 0) := by
  classical
  have b0 : ∀ i', 0 ≤ (0 : ι → ℤ) i' ∧ (0 : ι → ℤ) i' ≤ Q := fun _ => ⟨le_rfl, hQ.le⟩
  have b1 : ∀ i', 0 ≤ (Pi.single i 1 : ι → ℤ) i' ∧ (Pi.single i 1 : ι → ℤ) i' ≤ Q := by
    intro i'
    rcases eq_or_ne i' i with h | h
    · subst h; simp only [Pi.single_eq_same]; omega
    · simp only [Pi.single_eq_of_ne h]; omega
  have w0 : Int8 (0 : τ → ℤ) := fun _ => by simp
  have w1 : Int8 (Pi.single t 1 : τ → ℤ) := by
    intro t'
    rcases eq_or_ne t' t with h | h
    · subst h; simp
    · simp [Pi.single_eq_of_ne h]
  have h11 := hy j (Pi.single i 1) (Pi.single t 1) b1 w1
  have h10 := hy j (Pi.single i 1) 0 b1 w0
  have h01 := hy j 0 (Pi.single t 1) b0 w1
  have h00 := hy j 0 0 b0 w0
  have e1 : ∀ k, ((∑ i', c k i' * (Pi.single i 1 : ι → ℤ) i' + d k : ℤ) : ℚ) = c k i + d k := by
    intro k; simp [Pi.single_apply]
  have e0 : ∀ k, ((∑ i', c k i' * (0 : ι → ℤ) i' + d k : ℤ) : ℚ) = d k := by
    intro k; simp
  have g11 : ∑ i', ∑ t', Φ i' j t' * (((Pi.single i 1 : ι → ℤ) i' : ℤ) : ℚ) *
      (((Pi.single t 1 : τ → ℤ) t' : ℤ) : ℚ) = Φ i j t := by
    simp [Pi.single_apply]
  have g10 : ∑ i', ∑ t', Φ i' j t' * (((Pi.single i 1 : ι → ℤ) i' : ℤ) : ℚ) *
      (((0 : τ → ℤ) t' : ℤ) : ℚ) = 0 := by simp
  have g01 : ∑ i', ∑ t', Φ i' j t' * (((0 : ι → ℤ) i' : ℤ) : ℚ) *
      (((Pi.single t 1 : τ → ℤ) t' : ℤ) : ℚ) = 0 := by simp
  have g00 : ∑ i', ∑ t', Φ i' j t' * (((0 : ι → ℤ) i' : ℤ) : ℚ) *
      (((0 : τ → ℤ) t' : ℤ) : ℚ) = 0 := by simp
  simp only [e1, e0] at h11 h10 h01 h00
  rw [g11] at h11
  rw [g10] at h10
  rw [g01] at h01
  rw [g00] at h00
  have hsum : (∑ k, lam j k * ((c k i : ℚ) + d k) * v k (Pi.single t 1)) -
      (∑ k, lam j k * ((c k i : ℚ) + d k) * v k 0) -
      (∑ k, lam j k * (d k : ℚ) * v k (Pi.single t 1)) + (∑ k, lam j k * (d k : ℚ) * v k 0) =
      ∑ k, lam j k * (c k i : ℚ) * (v k (Pi.single t 1) - v k 0) := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    ring
  linarith

omit [DecidableEq ι] [Fintype J] in
/-- **Precision–multiplication trade-off.** An exact algorithm whose activation operands are
integer affine forms of inputs in `[0, Q]`, each fitting a window of `B + 1` integers, uses `R`
products with `Q · Σᵢ |W i| ≤ B · R` for any witness family `W`. -/
theorem tradeoff (Q B : ℤ) (hQ : 0 < Q) (Φ : ι → J → τ → ℚ) (c : κ → ι → ℤ) (d lo : κ → ℤ)
    (hc : ∀ k (x : ι → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ Q) →
      lo k ≤ ∑ i, c k i * x i + d k ∧ ∑ i, c k i * x i + d k ≤ lo k + B)
    (v : κ → (τ → ℤ) → ℚ) (lam : J → κ → ℚ) (p : J → (ι → ℤ) → ℚ) (q : J → (τ → ℤ) → ℚ)
    (hy : ∀ j (x : ι → ℤ) (w : τ → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ Q) → Int8 w →
      ∑ i, ∑ t, Φ i j t * x i * w t =
        ∑ k, lam j k * ((∑ i, c k i * x i + d k : ℤ) : ℚ) * v k w + p j x + q j w)
    (W : ι → Finset (J × τ))
    (hW : ∀ i, ∀ a ∈ W i, ∀ a' ∈ W i, Φ i a.1 a'.2 = if a = a' then 1 else 0) :
    Q * ∑ i, ((W i).card : ℤ) ≤ B * Fintype.card κ := by
  classical
  have coef := coef_of_exact Q hQ Φ c d v lam p q hy
  -- per input coordinate `i`: the products whose operand reads `xᵢ` factor the identity on `W i`
  have hcard : ∀ i, (W i).card ≤ (univ.filter fun k => c k i ≠ 0).card := by
    intro i
    set S := univ.filter fun k => c k i ≠ 0 with hS
    let A : Matrix (W i) S ℚ := fun a k => lam a.val.1 k.val * (c k.val i : ℚ)
    let Bm : Matrix S (W i) ℚ := fun k a' => v k.val (Pi.single a'.val.2 1) - v k.val 0
    have hAB : A * Bm = 1 := by
      ext a a'
      rw [Matrix.mul_apply, Matrix.one_apply]
      have h1 : ∑ k : S, A a k * Bm k a' =
          ∑ k, lam a.val.1 k * (c k i : ℚ) * (v k (Pi.single a'.val.2 1) - v k 0) := by
        change ∑ k : S, lam a.val.1 k.val * (c k.val i : ℚ) *
          (v k.val (Pi.single a'.val.2 1) - v k.val 0) = _
        rw [Finset.sum_coe_sort S
            (fun k => lam a.val.1 k * (c k i : ℚ) * (v k (Pi.single a'.val.2 1) - v k 0)), hS,
          Finset.sum_filter]
        refine Finset.sum_congr rfl fun k _ => ?_
        split_ifs with hk
        · rfl
        · rw [not_not.mp hk]; simp
      rw [h1, ← coef, hW i a.val a.property a'.val a'.property]
      rcases eq_or_ne a a' with h | h
      · subst h; simp
      · rw [ite_eq_right (fun h' => h (Subtype.ext h')), ite_eq_right h]
    have hr := Matrix.rank_mul_le_left A Bm
    rw [hAB, Matrix.rank_one] at hr
    have hw := Matrix.rank_le_card_width A
    simp only [Fintype.card_coe] at hr hw
    omega
  -- each operand reads at most `B / Q` inputs, counted with multiplicity `|c|`
  have hswap : ∑ i, ((univ.filter fun k => c k i ≠ 0).card : ℤ) =
      ∑ k, ((univ.filter fun i => c k i ≠ 0).card : ℤ) := by
    simp only [Finset.card_filter, Nat.cast_sum, Nat.cast_ite, Nat.cast_one, Nat.cast_zero]
    exact Finset.sum_comm
  have hk : ∀ k, Q * ((univ.filter fun i => c k i ≠ 0).card : ℤ) ≤ B := by
    intro k
    calc Q * ((univ.filter fun i => c k i ≠ 0).card : ℤ) ≤ Q * ∑ i, |c k i| :=
          mul_le_mul_of_nonneg_left (card_support_le (c k)) hQ.le
      _ ≤ B := operand_l1 Q B hQ.le (c k) (d k) (lo k) (hc k)
  calc Q * ∑ i, ((W i).card : ℤ) ≤ Q * ∑ i, ((univ.filter fun k => c k i ≠ 0).card : ℤ) :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => by exact_mod_cast hcard i) hQ.le
    _ = ∑ k, Q * ((univ.filter fun i => c k i ≠ 0).card : ℤ) := by rw [hswap, Finset.mul_sum]
    _ ≤ ∑ _k : κ, B := Finset.sum_le_sum fun k _ => hk k
    _ = B * Fintype.card κ := by rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; ring

omit [DecidableEq ι] [DecidableEq J] [DecidableEq τ] in
/-- **Structured maps** `y_j = Σ_{t : rel j t} x_{g j t} · w_t` in which an output reads distinct
inputs through distinct weights (`hg1`) and a weight reaches distinct inputs from distinct outputs
(`hg2`): convolutions of any stride, dilation and channel count, and matrix products. The bound is
`Q · N ≤ B · R`, where `N` is the number of multiplications of the direct algorithm. -/
theorem structured_tradeoff (Q B : ℤ) (hQ : 0 < Q) (rel : J → τ → Prop)
    [∀ j t, Decidable (rel j t)] (g : J → τ → ι)
    (hg1 : ∀ j t t', rel j t → rel j t' → g j t = g j t' → t = t')
    (hg2 : ∀ j j' t, rel j t → rel j' t → g j t = g j' t → j = j')
    (c : κ → ι → ℤ) (d lo : κ → ℤ)
    (hc : ∀ k (x : ι → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ Q) →
      lo k ≤ ∑ i, c k i * x i + d k ∧ ∑ i, c k i * x i + d k ≤ lo k + B)
    (v : κ → (τ → ℤ) → ℚ) (lam : J → κ → ℚ) (p : J → (ι → ℤ) → ℚ) (q : J → (τ → ℤ) → ℚ)
    (hy : ∀ j (x : ι → ℤ) (w : τ → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ Q) → Int8 w →
      ∑ t ∈ univ.filter (rel j), (x (g j t) : ℚ) * w t =
        ∑ k, lam j k * ((∑ i, c k i * x i + d k : ℤ) : ℚ) * v k w + p j x + q j w) :
    Q * ((univ.filter fun a : J × τ => rel a.1 a.2).card : ℤ) ≤ B * Fintype.card κ := by
  classical
  let Φ : ι → J → τ → ℚ := fun i j t => if rel j t ∧ g j t = i then 1 else 0
  let W : ι → Finset (J × τ) := fun i => univ.filter fun a => rel a.1 a.2 ∧ g a.1 a.2 = i
  have hy' : ∀ j (x : ι → ℤ) (w : τ → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ Q) → Int8 w →
      ∑ i, ∑ t, Φ i j t * x i * w t =
        ∑ k, lam j k * ((∑ i, c k i * x i + d k : ℤ) : ℚ) * v k w + p j x + q j w := by
    intro j x w hx hw
    rw [← hy j x w hx hw, Finset.sum_comm, Finset.sum_filter]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases hr : rel j t
    · simp [Φ, hr]
    · simp [Φ, hr]
  have hW : ∀ i, ∀ a ∈ W i, ∀ a' ∈ W i, Φ i a.1 a'.2 = if a = a' then 1 else 0 := by
    intro i a ha a' ha'
    simp only [W, Finset.mem_filter, Finset.mem_univ, true_and] at ha ha'
    simp only [Φ]
    by_cases haa : a = a'
    · subst haa; simp [ha.1, ha.2]
    · rw [ite_eq_right haa, ite_eq_right]
      rintro ⟨hr, hgi⟩
      apply haa
      have ht : a'.2 = a.2 := hg1 a.1 a'.2 a.2 hr ha.1 (hgi.trans ha.2.symm)
      have hj : a.1 = a'.1 := hg2 a.1 a'.1 a.2 ha.1 (ht ▸ ha'.1) (by rw [ha.2, ← ha'.2, ht])
      exact Prod.ext hj ht.symm
  have hsum : ∑ i, ((W i).card : ℤ) = (univ.filter fun a : J × τ => rel a.1 a.2).card := by
    rw [Finset.card_eq_sum_card_fiberwise (f := fun a => g a.1 a.2) (t := univ)
      (fun a _ => Finset.mem_coe.mpr (Finset.mem_univ _))]
    push_cast
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [W, Finset.filter_filter]
  rw [← hsum]
  exact tradeoff Q B hQ Φ c d lo hc v lam p q hy' W hW

end Bilinear

/-- **The direct 1-D convolution is optimal.** Every exact algorithm computing
`y_j = Σ_{t < r} x_{j+t} · w_t` (`j < m`) whose activation operands are 8-bit integer affine forms
of 8-bit codes uses at least `m · r` multiplications, as many as the direct algorithm. -/
theorem conv1d_direct_optimal (m r : ℕ) {κ : Type*} [Fintype κ]
    (c : κ → Fin (m + r) → ℤ) (d lo : κ → ℤ)
    (hc : ∀ k (x : Fin (m + r) → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
      lo k ≤ ∑ i, c k i * x i + d k ∧ ∑ i, c k i * x i + d k ≤ lo k + 255)
    (v : κ → (Fin r → ℤ) → ℚ) (lam : Fin m → κ → ℚ) (p : Fin m → (Fin (m + r) → ℤ) → ℚ)
    (q : Fin m → (Fin r → ℤ) → ℚ)
    (hy : ∀ (j : Fin m) (x : Fin (m + r) → ℤ) (w : Fin r → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
      Int8 w →
      ∑ t : Fin r, (x ⟨j + t, by omega⟩ : ℚ) * w t =
        ∑ k, lam j k * ((∑ i, c k i * x i + d k : ℤ) : ℚ) * v k w + p j x + q j w) :
    m * r ≤ Fintype.card κ := by
  have h := structured_tradeoff 255 255 (by norm_num) (fun _ _ => True)
    (fun (j : Fin m) (t : Fin r) => (⟨j + t, by omega⟩ : Fin (m + r)))
    (fun j t t' _ _ h => by simp only [Fin.mk.injEq] at h; exact Fin.ext (by omega))
    (fun j j' t _ _ h => by simp only [Fin.mk.injEq] at h; exact Fin.ext (by omega))
    c d lo hc v lam p q (fun j x w hx hw => by simpa using hy j x w hx hw)
  simp only [Finset.filter_true, Finset.card_univ, Fintype.card_prod, Fintype.card_fin] at h
  push_cast at h
  have : ((m * r : ℕ) : ℤ) ≤ Fintype.card κ := by push_cast; linarith
  exact_mod_cast this

/-- The direct 1-D algorithm: product `(j, t)` multiplies the code `x_{j+t}` by the weight `w_t`. -/
def directC (m r : ℕ) (k : Fin m × Fin r) (i : Fin (m + r)) : ℤ :=
  if i = ⟨k.1 + k.2, by have := k.1.isLt; have := k.2.isLt; omega⟩ then 1 else 0

/-- **The bound is attained**, so the hypotheses of `conv1d_direct_optimal` can be met: the direct
algorithm, with `m · r` products whose activation operands are the 8-bit codes themselves, is
exact. -/
theorem conv1d_direct_attains (m r : ℕ) : m * r = Fintype.card (Fin m × Fin r) ∧
    ∃ (_hc : ∀ k (x : Fin (m + r) → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
        0 ≤ ∑ i, directC m r k i * x i + 0 ∧ ∑ i, directC m r k i * x i + 0 ≤ 0 + 255)
      (_hy : ∀ (j : Fin m) (x : Fin (m + r) → ℤ) (w : Fin r → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
        Int8 w →
        ∑ t : Fin r, (x ⟨j + t, by omega⟩ : ℚ) * w t =
          ∑ k : Fin m × Fin r, (if k.1 = j then 1 else 0) *
              ((∑ i, directC m r k i * x i + 0 : ℤ) : ℚ) * (w k.2 : ℚ) + 0 + 0),
      m * r ≤ Fintype.card (Fin m × Fin r) := by
  have hsum : ∀ (k : Fin m × Fin r) (x : Fin (m + r) → ℤ),
      ∑ i, directC m r k i * x i = x ⟨k.1 + k.2, by have := k.1.isLt; have := k.2.isLt; omega⟩ := by
    intro k x
    simp [directC, ite_mul, Finset.sum_ite_eq']
  have hc : ∀ k (x : Fin (m + r) → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
      0 ≤ ∑ i, directC m r k i * x i + 0 ∧ ∑ i, directC m r k i * x i + 0 ≤ 0 + 255 := by
    intro k x hx
    rw [hsum]; simpa using hx _
  have hy : ∀ (j : Fin m) (x : Fin (m + r) → ℤ) (w : Fin r → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
      Int8 w →
      ∑ t : Fin r, (x ⟨j + t, by omega⟩ : ℚ) * w t =
        ∑ k : Fin m × Fin r, (if k.1 = j then 1 else 0) *
            ((∑ i, directC m r k i * x i + 0 : ℤ) : ℚ) * (w k.2 : ℚ) + 0 + 0 := by
    intro j x w _ _
    simp only [hsum, add_zero, Fintype.sum_prod_type, ite_mul, one_mul, zero_mul]
    simp
  exact ⟨by simp, hc, hy, conv1d_direct_optimal m r (directC m r) (fun _ => 0) (fun _ => 0) hc
    (fun k w => (w k.2 : ℚ)) (fun j k => if k.1 = j then 1 else 0) (fun _ _ => 0) (fun _ _ => 0) hy⟩

/-- The input pixel that output `(h, w)` reads through kernel tap `(a, b)` at stride `s`. -/
def tap (H W KH KW s : ℕ) (h : Fin H) (w : Fin W) (a : Fin KH) (b : Fin KW) :
    Fin (s * H + KH) × Fin (s * W + KW) :=
  (⟨s * h + a, Nat.add_lt_add_of_le_of_lt (Nat.mul_le_mul_left s h.isLt.le) a.isLt⟩,
   ⟨s * w + b, Nat.add_lt_add_of_le_of_lt (Nat.mul_le_mul_left s w.isLt.le) b.isLt⟩)

/-- **The direct 2-D multi-channel convolution is optimal** (any stride `s ≥ 1`, `KH × KW` kernel,
`IC → OC` channels, `H × W` output). Every exact algorithm computing
`y[o, h, w] = Σ_{c, a, b} x[c, s·h + a, s·w + b] · W[o, c, a, b]` whose activation operands are
8-bit integer affine forms of 8-bit codes uses at least `OC·H·W · IC·KH·KW` multiplications, as
many as the direct algorithm that FPQ's int8 kernels run. -/
theorem conv2d_direct_optimal (OC IC H W KH KW s : ℕ) (hs : 0 < s) {κ : Type*} [Fintype κ]
    (c : κ → Fin IC × (Fin (s * H + KH) × Fin (s * W + KW)) → ℤ) (d lo : κ → ℤ)
    (hc : ∀ k (x : Fin IC × (Fin (s * H + KH) × Fin (s * W + KW)) → ℤ),
      (∀ i, 0 ≤ x i ∧ x i ≤ 255) →
      lo k ≤ ∑ i, c k i * x i + d k ∧ ∑ i, c k i * x i + d k ≤ lo k + 255)
    (v : κ → (Fin OC × (Fin IC × Fin KH × Fin KW) → ℤ) → ℚ)
    (lam : Fin OC × Fin H × Fin W → κ → ℚ)
    (p : Fin OC × Fin H × Fin W → (Fin IC × (Fin (s * H + KH) × Fin (s * W + KW)) → ℤ) → ℚ)
    (q : Fin OC × Fin H × Fin W → (Fin OC × (Fin IC × Fin KH × Fin KW) → ℤ) → ℚ)
    (hy : ∀ (j : Fin OC × Fin H × Fin W) (x : Fin IC × (Fin (s * H + KH) × Fin (s * W + KW)) → ℤ)
      (w : Fin OC × (Fin IC × Fin KH × Fin KW) → ℤ), (∀ i, 0 ≤ x i ∧ x i ≤ 255) → Int8 w →
      ∑ t ∈ univ.filter (fun t : Fin OC × (Fin IC × Fin KH × Fin KW) => t.1 = j.1),
          (x (t.2.1, tap H W KH KW s j.2.1 j.2.2 t.2.2.1 t.2.2.2) : ℚ) * w t =
        ∑ k, lam j k * ((∑ i, c k i * x i + d k : ℤ) : ℚ) * v k w + p j x + q j w) :
    OC * H * W * (IC * KH * KW) ≤ Fintype.card κ := by
  have h := structured_tradeoff 255 255 (by norm_num)
    (fun (j : Fin OC × Fin H × Fin W) (t : Fin OC × (Fin IC × Fin KH × Fin KW)) => t.1 = j.1)
    (fun j t => (t.2.1, tap H W KH KW s j.2.1 j.2.2 t.2.2.1 t.2.2.2))
    (fun j t t' h1 h2 hg => by
      simp only [tap, Prod.mk.injEq, Fin.mk.injEq] at hg
      obtain ⟨hc', ha, hb⟩ := hg
      exact Prod.ext (h1.trans h2.symm)
        (Prod.ext hc' (Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega)))))
    (fun j j' t h1 h2 hg => by
      simp only [tap, Prod.mk.injEq, Fin.mk.injEq, add_left_inj] at hg
      obtain ⟨-, ha, hb⟩ := hg
      exact Prod.ext (h1.symm.trans h2)
        (Prod.ext (Fin.ext (Nat.eq_of_mul_eq_mul_left hs ha))
          (Fin.ext (Nat.eq_of_mul_eq_mul_left hs hb))))
    c d lo hc v lam p q hy
  have hfib : ∀ o : Fin OC,
      (univ.filter fun t : Fin OC × (Fin IC × Fin KH × Fin KW) => t.1 = o).card = IC * KH * KW := by
    intro o
    have : (univ.filter fun t : Fin OC × (Fin IC × Fin KH × Fin KW) => t.1 = o) =
        ({o} : Finset (Fin OC)) ×ˢ univ := by
      ext t
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_product,
        Finset.mem_singleton, and_true]
    rw [this, Finset.card_product, Finset.card_singleton, Finset.card_univ]
    simp [Fintype.card_prod, Fintype.card_fin, mul_assoc]
  have hcount : (univ.filter fun a :
      (Fin OC × Fin H × Fin W) × (Fin OC × (Fin IC × Fin KH × Fin KW)) =>
      a.2.1 = a.1.1).card = OC * H * W * (IC * KH * KW) := by
    rw [Finset.card_filter, Fintype.sum_prod_type]
    simp only [Finset.sum_boole, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, Fintype.card_prod, smul_eq_mul, Nat.cast_id, hfib]
    ring
  rw [hcount] at h
  push_cast at h
  have : (((OC * H * W * (IC * KH * KW)) : ℕ) : ℤ) ≤ Fintype.card κ := by push_cast; linarith
  exact_mod_cast this

end Barrier
