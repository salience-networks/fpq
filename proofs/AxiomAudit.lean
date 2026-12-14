import Proofs
import Lean

/-!
# Axiom audit

Checks every theorem declared in the `Proofs` library (all modules `Proofs.*`, including the auxiliary theorems
the elaborator generates, such as equation lemmas) and reports any axiom outside Lean's standard three:
`propext`, `Classical.choice` and `Quot.sound`. A `sorry` anywhere would show up as `sorryAx`.

Run from `proofs/` after `lake build`:

    lake env lean AxiomAudit.lean
-/

open Lean Elab Command

elab "#audit_axioms" : command => do
  let env ← getEnv
  let mods := env.allImportedModuleNames
  let standard : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let thms := env.constants.fold (init := #[]) fun acc n ci =>
    match env.getModuleIdxFor? n with
    | some idx =>
      if (`Proofs).isPrefixOf mods[idx.toNat]! && ci matches .thmInfo _ then acc.push n else acc
    | none => acc
  let mut used : NameSet := {}
  let mut outside : Nat := 0
  for n in thms do
    let axs ← collectAxioms n
    for a in axs do
      used := used.insert a
    let extra := axs.filter fun a => !standard.contains a
    unless extra.isEmpty do
      outside := outside + 1
      logInfo m!"{n} uses {extra}"
  logInfo m!"theorems audited: {thms.size}; axioms used: {used.toList}; theorems using other axioms: {outside}"

#audit_axioms
