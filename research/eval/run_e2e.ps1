# Full COCO val2017 end2end mAP (rect=False) for the PyTorch fp32 reference and native engines; rows go to
# research/results/map.jsonl.
param([int]$Threads = 6, [int]$Subset = 0, [string[]]$Runs = @("torch:e2e_fp32_torch",
      "native:e2e_native_fp32:artifacts/qnative/yolo26n_fp32/yolo26n_fp32.dll",
      "native:e2e_native_q8gptq:artifacts/qnative/yolo26n_q8gptq/yolo26n_q8gptq.dll"))
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = Join-Path $root "toolchain\py\Scripts\python.exe"
Set-Location $root
foreach ($r in $Runs) {
  $p = $r.Split(":", 3)
  $cmd = @("research/eval/native_map.py", "--engine", $p[0], "--tag", $p[1], "--threads", $Threads)
  if ($p.Length -gt 2) { $cmd += @("--lib", $p[2]) }
  if ($Subset -gt 0) { $cmd += @("--subset", $Subset) }
  $out = & $py @cmd 2>&1 | Select-String '^\{"weights"'
  Write-Output $out.Line
}
