import Mathlib
import Proofs.Fp32

/-!
# Backward-error refinement over a network graph (draft, round 17)

A network in topological order: node `i` applies `op i` to the values of earlier nodes. A *perturbed run* is a
valuation `v` in which every node's value is its exact operation applied to (perturbed) earlier values, plus an
output perturbation:

  `v i = op i (fun j _ => v j + ε i j) + δ i`.

* `run_unique`: the perturbations determine the run (strong induction over the topological order), so "the
  deployed outputs are a perturbed run of the original network" is a statement about one well-defined function
  of the perturbations.
* `refines`: an implementation whose node `i` reads values `x i j` within `s i j` of the earlier nodes' values and
  produces a value within `r i` of the exact operation on what it read is exactly a perturbed run of the original
  network, with `‖ε i j‖ ≤ s i j` and `‖δ i‖ ≤ r i`. Nothing is propagated through later nodes, so nothing
  amplifies: this is the backward form of the per-layer theorems (`Fp32.deployed_*`, `QOnce.*`).
-/

namespace Refine

/-- Node `i` sees only the values of nodes `j < i`. -/
def Net (n : ℕ) (V : Type*) := (i : Fin n) → ((j : Fin n) → j < i → V) → V

variable {n : ℕ} {V : Type*}

/-- `v` is a run of `N` with input perturbations `ε` (per edge) and output perturbations `δ` (per node). -/
def IsRun [Add V] (N : Net n V) (ε : Fin n → Fin n → V) (δ : Fin n → V) (v : Fin n → V) : Prop :=
  ∀ i, v i = N i (fun j _ => v j + ε i j) + δ i

/-- The perturbations determine the run. -/
theorem run_unique [Add V] (N : Net n V) (ε : Fin n → Fin n → V) (δ : Fin n → V) (v w : Fin n → V)
    (hv : IsRun N ε δ v) (hw : IsRun N ε δ w) : v = w := by
  funext i
  induction i using WellFoundedLT.induction with
  | _ i ih =>
    rw [hv i, hw i]
    congr 2
    funext j hj
    rw [ih j hj]

/-- **Refinement.** If node `i` of an implementation reads `x i j` within `s i j` of node `j`'s value and outputs
a value within `r i` of `op i` applied to what it read, then the implementation is exactly a perturbed run of the
original network with per-edge input perturbations bounded by `s` and per-node output perturbations bounded
by `r`. -/
theorem refines [SeminormedAddCommGroup V] (N : Net n V) (v : Fin n → V) (x : Fin n → Fin n → V)
    (s : Fin n → Fin n → ℝ) (r : Fin n → ℝ)
    (hx : ∀ i j, j < i → ‖x i j - v j‖ ≤ s i j) (hv : ∀ i, ‖v i - N i (fun j _ => x i j)‖ ≤ r i) :
    ∃ ε : Fin n → Fin n → V, ∃ δ : Fin n → V,
      (∀ i j, j < i → ‖ε i j‖ ≤ s i j) ∧ (∀ i, ‖δ i‖ ≤ r i) ∧ IsRun N ε δ v := by
  refine ⟨fun i j => x i j - v j, fun i => v i - N i (fun j _ => x i j), hx, hv, fun i => ?_⟩
  have e : (fun (j : Fin n) (_ : j < i) => v j + (x i j - v j)) = fun j _ => x i j := by
    funext j _
    abel
  simp only [e]
  abel

/-- Elementwise form for tensors `P → ℝ` with a bound per element (per-pixel grids give per-element radii). -/
theorem refines_pointwise {P : Type*} (N : Net n (P → ℝ)) (v : Fin n → P → ℝ) (x : Fin n → Fin n → P → ℝ)
    (s : Fin n → Fin n → P → ℝ) (r : Fin n → P → ℝ)
    (hx : ∀ i j, j < i → ∀ p, |x i j p - v j p| ≤ s i j p)
    (hv : ∀ i p, |v i p - N i (fun j _ => x i j) p| ≤ r i p) :
    ∃ ε : Fin n → Fin n → P → ℝ, ∃ δ : Fin n → P → ℝ,
      (∀ i j, j < i → ∀ p, |ε i j p| ≤ s i j p) ∧ (∀ i p, |δ i p| ≤ r i p) ∧ IsRun N ε δ v := by
  refine ⟨fun i j => x i j - v j, fun i => v i - N i (fun j _ => x i j), fun i j hj p => hx i j hj p,
    fun i p => hv i p, fun i => ?_⟩
  have e : (fun (j : Fin n) (_ : j < i) => v j + (x i j - v j)) = fun j _ => x i j := by
    funext j _
    abel
  simp only [e]
  abel

open QOnce in
/-- **Per-node radius of a deployed quantize-once 1×1 layer** (backward form of `Fp32.deployed_pointwise`): measured
against the exact layer applied to the values the engine holds (`Lin + D * c k`, the producer's decoded codes),
the stored output is off by about half an output step plus the SiLU and fp32 terms. No weight sum appears: in
backward form the layer's input error is not propagated through `W`. -/
theorem pointwise_node {K : ℕ} (hK : K ≤ 65793) (c wq : Fin K → ℤ) (acc : ℤ)
    (hacc : acc = Wrap.accum 32 0 ((List.finRange K).map fun k => c k * wq k)) (Lin D sw b bs εb : ℝ)
    (hc : ∀ k, 0 ≤ c k ∧ c k ≤ 255) (hw : ∀ k, -128 ≤ wq k ∧ wq k ≤ 127)
    (hb : |bs - (b + sw * Lin * ∑ k, (wq k : ℝ))| ≤ εb)
    (u η a s z y εa Lo dd U : ℝ) (hu : 0 ≤ u)
    (ha : |a - acc| ≤ u * |(acc : ℝ)|) (hs : |s - D * sw| ≤ u * |D * sw| + η)
    (hz : |z - (a * s + bs)| ≤ u * |a * s + bs| + η)
    (hy : |y - silu z| ≤ εa) (hq : |Lo + dd * U - y| ≤ dd * (1 / 2 + 1 / 10000)) :
    |Lo + dd * U - silu (∑ k, (Lin + D * c k) * (sw * wq k) + b)| ≤
      dd * (1 / 2 + 1 / 10000) + εa + 32 / 25 * (εb +
        (((1 + u) ^ 3 - 1) * |D * sw * acc| + u * |bs| + ((1 + u) ^ 2 * |(acc : ℝ)| + 1) * η)) := by
  have h := Fp32.deployed_pointwise hK (fun k => Lin + D * c k) (fun _ => 0) c wq acc hacc Lin D sw b bs εb hc hw
    (fun k => by simp) hb u η a s z y εa Lo dd U hu ha hs hz hy hq
  simpa using h

open QOnce in
/-- **Per-node radius of a deployed split-K consumer** (a 1×1 layer reading a concatenation of `S` producers, each
on its own grid; backward form of `Fp32.deployed_splitK`). -/
theorem splitK_node {S : ℕ} (K : Fin S → ℕ) (hK : ∀ s, K s ≤ 65793)
    (c wq : ∀ s, Fin (K s) → ℤ) (acc : Fin S → ℤ)
    (hacc : ∀ s, acc s = Wrap.accum 32 0 ((List.finRange (K s)).map fun k => c s k * wq s k))
    (Lin Δ : Fin S → ℝ) (sw b bs εb : ℝ)
    (hc : ∀ s k, 0 ≤ c s k ∧ c s k ≤ 255) (hw : ∀ s k, -128 ≤ wq s k ∧ wq s k ≤ 127)
    (hb : |bs - (b + sw * ∑ s, Lin s * ∑ k, (wq s k : ℝ))| ≤ εb)
    (u η : ℝ) (hu : 0 ≤ u) (hη : 0 ≤ η) (a f : ℕ → ℝ) (hf0 : f 0 = 0)
    (ha : ∀ s : Fin S, |a s - acc s| ≤ u * |(acc s : ℝ)|)
    (hf : ∀ s : Fin S, |f ((s : ℕ) + 1) - (a s * Δ s + f s)| ≤ u * |a s * Δ s + f s| + η)
    (z y εa Lo dd U : ℝ) (hz : |z - (f S * sw + bs)| ≤ u * |f S * sw + bs| + η)
    (hy : |y - silu z| ≤ εa) (hq : |Lo + dd * U - y| ≤ dd * (1 / 2 + 1 / 10000)) :
    |Lo + dd * U - silu (∑ s, ∑ k, (Lin s + Δ s * c s k) * (sw * wq s k) + b)| ≤
      dd * (1 / 2 + 1 / 10000) + εa + 32 / 25 * (εb +
        (((1 + u) ^ (S + 2) - 1) * (|sw| * ∑ s, |(acc s : ℝ) * Δ s|) + u * |bs| +
          (S * (1 + u) ^ (S + 1) * |sw| + 1) * η)) := by
  have h := Fp32.deployed_splitK K hK (fun s k => Lin s + Δ s * c s k) (fun _ _ => 0) c wq acc hacc Lin Δ sw b bs
    εb hc hw (fun s k => by simp) hb u η hu hη a f hf0 ha hf z y εa Lo dd U hz hy hq
  simpa using h

/-- **Per-edge radius of a K×K consumer's re-grid** (backward form of `QOnce.regrid_err`): the re-gridded value
the consumer reads differs from the producer's decoded value by at most about half a tile step. -/
theorem regrid_edge (q M : ℕ) (Lin D DT : ℝ) (hq : q ≤ 255) (hDT : 0 < DT)
    (hM : |(M : ℝ) - 32768 * D / DT| ≤ 1) :
    |(Lin + DT * (QOnce.mulhrs q M : ℝ)) - (Lin + D * q)| ≤ DT / 2 + 255 * DT / 32768 := by
  have h := QOnce.regrid_err q M D DT hq hDT hM
  have e : (Lin + DT * (QOnce.mulhrs q M : ℝ)) - (Lin + D * q) = DT * (QOnce.mulhrs q M : ℝ) - D * q := by ring
  rw [e]
  exact h

end Refine
