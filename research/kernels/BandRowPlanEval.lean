import Proofs.Band
open Band

/-! The Lean transcriptions of the engine's band row plan (`Band.topC`, `botC`, `gtop`, `gbotC`, which carry the
proven specifications in `proofs/Proofs/Band.lean`) over the same argument grid as `band_rowplan_check.c`, in
the same order and format, for a line-by-line comparison with the C functions copied from `q8_band.h`:

    python research/kernels/band_rowplan_extract.py research/qnative/runtime/q8_band.h band_rowplan_fns.h
    zig cc -O2 -std=gnu11 -I . research/kernels/band_rowplan_check.c -o check.exe ; ./check.exe   (writes c_out.txt)
    cd proofs ; lake env lean --run ../research/kernels/BandRowPlanEval.lean <dir>/lean_out.txt
    cmp c_out.txt lean_out.txt

Result (2026-12-12): 211,320 lines, identical. -/

def rng (a n : ℕ) : List ℤ := (List.range' a n).map (fun k => (k : ℤ))

def fmt (xs : List ℤ) : String := " ".intercalate (xs.map toString)

def main (args : List String) : IO Unit := do
  let h ← IO.FS.Handle.mk (args.headD "lean_out.txt") IO.FS.Mode.write
  for Hs in ([1, 2, 5, 20, 40] : List ℤ) do
    for Ts in rng 0 Hs.toNat do
      for K in ([1, 2, 3, 5, 7] : List ℤ) do
        for s in ([1, 2, 3] : List ℤ) do
          for p in rng 0 4 do
            for OH in rng 1 50 do
              h.putStrLn (fmt [Ts, Hs, K, s, p, OH, topC Ts K s p OH, botC Ts Hs s p OH])
  for OH in rng 1 60 do
    for g in rng 1 4 do
      for t in rng 0 OH.toNat do
        h.putStrLn (fmt [OH, g, t, t / g * g, gbotC t g OH])
