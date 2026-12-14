# Run several COCO mAP variants sequentially (full val2017), appending to research/results/map.jsonl.
param([string[]]$Variants = @("w8_only", "a8pixel_only", "w8_a8pixel", "w10_a8pixel", "a8tensor_only", "w10_only"),
      [int]$Threads = 8, [int]$Subset = 0)
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # repository root
$py = "$root\toolchain\py\Scripts\python.exe"
foreach ($v in $Variants) {
  & $py "$root\research\eval\coco_map.py" --variant $v --threads $Threads --subset $Subset 2>&1 | Select-Object -Last 1
}
"VARIANTS_DONE"
