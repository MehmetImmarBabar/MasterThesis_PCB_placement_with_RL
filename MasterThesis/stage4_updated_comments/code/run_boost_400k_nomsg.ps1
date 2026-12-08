# Boost converter ABLATION: plain PPO (no_message encoder, no GNN message passing),
# ppo_random only, seeds 7/17/27, 400k steps — same budget as the gnn_1layer run.
# Prints wall-clock start/end time and total duration at the end.

$python = "C:\Users\ekung\Desktop\KU Lueven\Master Thesis\Buck_converter\environment\Scripts\python.exe"
Set-Location "C:\Users\ekung\Desktop\KU Lueven\Master Thesis\github\MasterThesis_PCB_placement_with_RL\MasterThesis\stage4_updated_comments\code"

$start = Get-Date
Write-Host ("[timing] Started : {0}" -f $start.ToString("yyyy-MM-dd HH:mm:ss"))

& $python run_buck_ppo.py `
  --sch test_circuit/boost_schematic.kicad_sch `
  --pcb test_circuit/boost_schematic.kicad_pcb `
  --input-nets VCC `
  --output-nets /V_out `
  --encoders no_message `
  --conditions ppo_random `
  --timesteps 400000 `
  --checkpoint-every 10000 `
  --max-minutes 2160 `
  --out-dir outputs_boost_ppo_dynamic

$end = Get-Date
$elapsed = $end - $start
Write-Host ("[timing] Started : {0}" -f $start.ToString("yyyy-MM-dd HH:mm:ss"))
Write-Host ("[timing] Finished: {0}" -f $end.ToString("yyyy-MM-dd HH:mm:ss"))
Write-Host ("[timing] Elapsed : {0:d2}h {1:d2}m {2:d2}s" -f [int]$elapsed.TotalHours, $elapsed.Minutes, $elapsed.Seconds)
