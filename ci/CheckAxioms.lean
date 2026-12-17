import PATP
import HLPATP

/-!
# Axiom audit for the PATP and HLPATP libraries

Run with `lake env lean ci/CheckAxioms.lean` after `lake build`.

For every declaration in the `PATP` and `HLPATP` namespaces it computes the
axioms the declaration depends on, as `#print axioms` would, and fails if any
of them is outside the standard three: `propext`, `Classical.choice`,
`Quot.sound`. A `sorry` shows up here as `sorryAx`, a `native_decide` as
`Lean.ofReduceBool`, and a declared `axiom` under its own name, so all three
make the check fail.
-/

open Lean Elab Command

/-- Axioms that the project is allowed to depend on. -/
def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- Namespaces that belong to this project. -/
def projectRoots : List Name := [`PATP, `HLPATP]

elab "#audit_project_axioms" : command => do
  let env ← getEnv
  let decls := env.constants.fold (init := (#[] : Array (Name × ConstantInfo)))
    -- `privateToUserName` strips the `_private.…` prefix, so private
    -- declarations are audited too; `collectAxioms` still gets the real name.
    fun acc n ci =>
      if projectRoots.contains (privateToUserName n).getRoot then acc.push (n, ci) else acc
  let mut theorems := 0
  let mut bad : Array (Name × Array Name) := #[]
  for (n, ci) in decls do
    if ci matches .thmInfo _ then theorems := theorems + 1
    let axs ← collectAxioms n
    let extra := axs.filter (fun a => !allowedAxioms.contains a)
    unless extra.isEmpty do bad := bad.push (n, extra)
  logInfo m!"Checked {decls.size} declarations ({theorems} theorems) in {projectRoots}."
  if bad.isEmpty then
    logInfo m!"OK: only {allowedAxioms} are used."
  else
    let lines := bad.toList.map fun (n, axs) => m!"  {n}: {axs.toList}"
    throwError m!"Non-standard axioms found in {bad.size} declarations:\n" ++
      MessageData.joinSep lines "\n"

#audit_project_axioms
