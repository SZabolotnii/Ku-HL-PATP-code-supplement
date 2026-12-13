import Lake
open Lake DSL

package HLPATP where
  srcDir := "Lean"

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "v4.26.0"

@[default_target]
lean_lib PATP where
  roots := #[`PATP]

@[default_target]
lean_lib HLPATP where
  roots := #[`HLPATP]
