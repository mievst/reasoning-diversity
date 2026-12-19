import Mathlib
import Lean.Util.CollectAxioms

open Lean Elab Command

private def allowedAxioms : List Name := [`propext, `Classical.choice, `Quot.sound]

private partial def hasForbiddenSyntax : Syntax → Bool
  | .node _ _ args => args.any hasForbiddenSyntax
  | .atom _ token => ["run_tac", "run_elab", "set_option", "sorry", "admit"].contains token
  | _ => false

private partial def tacticTrace (tree : InfoTree) (acc : Array String) : Array String :=
  match tree with
  | .context _ child => tacticTrace child acc
  | .node info children =>
    let acc := match info with
      | .ofTacticInfo t =>
        match t.stx.getHeadInfo with
        | .original .. => acc.push t.stx.getKind.toString
        | _ => acc
      | _ => acc
    children.foldl (fun acc child => tacticTrace child acc) acc
  | .hole _ => acc

-- Parse the submitted proof as a term in isolation. It cannot append Lean commands.
elab "#rd_check " statement:str proof:str : command => do
  let env ← getEnv
  let parse (input : String) : CommandElabM Term := do
    match Parser.runParserCategory env `term input with
    | .ok stx => return ⟨stx⟩
    | .error err => throwError "{err}"
  let type ← parse statement.getString
  let value ← parse proof.getString
  if hasForbiddenSyntax value then
    throwError "Forbidden proof syntax"
  let target := mkIdent `rd_target
  let declaration ← `(theorem $target : $type := $value)
  withEnableInfoTree true (elabCommand declaration)
  let some (.thmInfo thm) := (← getEnv).find? `rd_target
    | throwError "Expected rd_target theorem"
  let axioms ← collectAxioms `rd_target
  for name in axioms do
    unless allowedAxioms.contains name do
      throwError "Forbidden axiom: {name}"
  let premises := thm.value.getUsedConstants.filterMap fun name =>
    match env.find? name with
    | some (.thmInfo _) => some name.toString
    | _ => none
  let info ← getInfoState
  let tactics := info.trees.foldl
    (fun acc tree => tacticTrace (tree.substitute info.assignment) acc) #[]
  let result := Json.mkObj [
    ("axioms", toJson (axioms.map Name.toString)),
    ("premises", toJson premises),
    ("tactics", toJson tactics)]
  logInfo m!"RD_TRACE {result.compress}"
