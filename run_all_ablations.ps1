# run_all_ablations.ps1
# Последовательный запуск прогонов WebAgent-RL+ v2
# Без-LLM прогоны запускаются ПАРАЛЛЕЛЬНО с LLM-прогонами
#
# Использование:
#   cd C:\DIPLOM\webagent_rl_plus
#   powershell -ExecutionPolicy Bypass -File run_all_ablations.ps1

$IMAGE = "webagent_rl_plus-agent:latest"
$MINIWOB_URL = "http://host.docker.internal:8082/miniwob/html/miniwob/"
$MODELS_PATH = "C:\DIPLOM\models"
$CODE_PATH = "C:\DIPLOM\webagent_rl_plus"
$TOTAL_STEPS = 50000

function Start-Run {
    param(
        [string]$Name,
        [string]$Curriculum,
        [string]$RewardFusion,
        [string]$Hierarchy,
        [string]$UseLlm,
        [int]$Seed,
        [string]$Display = ":99"
    )

    $csv_path = "$CODE_PATH\outputs\$Name.csv"
    if (Test-Path $csv_path) {
        $lines = (Get-Content $csv_path).Count
        if ($lines -gt 700) {
            Write-Host "  SKIP $Name - CSV already has $lines lines" -ForegroundColor Yellow
            return $false
        }
    }

    docker rm -f $Name 2>$null | Out-Null

    $dispNum = $Display.TrimStart(":")
    $bashCmd = "rm -f /tmp/.X${dispNum}-lock; Xvfb ${Display} -screen 0 1280x1024x24 -ac & sleep 2; export DISPLAY=${Display}; cd /workspace/webagent_rl_plus; python train_miniwob.py --config-name=multirun use_curriculum=${Curriculum} use_reward_fusion=${RewardFusion} use_hierarchy=${Hierarchy} use_llm=${UseLlm} seed=${Seed} run_name=${Name} ppo.total_env_steps=${TOTAL_STEPS} llm.model_name=/models/Qwen2.5-7B-Instruct llm.attn_implementation=eager n_parallel_envs=1 env.headless=true ppo.mini_batch_size=8"

    docker run -d --name $Name --gpus all -e "MINIWOB_URL=$MINIWOB_URL" -e "PYTHONPATH=/workspace" -e "CUDA_VISIBLE_DEVICES=0" -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512" -e "PYTHONUNBUFFERED=1" -e "DISPLAY=$Display" -v "${CODE_PATH}:/workspace/webagent_rl_plus" -v "${MODELS_PATH}:/models" $IMAGE bash -c "$bashCmd"

    if ($LASTEXITCODE -ne 0) {
        Write-Host "  FAILED to start $Name!" -ForegroundColor Red
        return $false
    }
    Write-Host "  Started: $Name (seed=$Seed  llm=$UseLlm  display=$Display)" -ForegroundColor Green
    return $true
}

function Wait-Run {
    param([string]$Name)

    $csv_path = "$CODE_PATH\outputs\$Name.csv"

    $exists = docker ps -a --filter "name=$Name" --format "{{.Names}}" 2>$null
    if (-not $exists) {
        Write-Host "  Container $Name not found - skipping wait" -ForegroundColor Yellow
        return
    }

    Write-Host "  Waiting for $Name..." -ForegroundColor Gray
    docker wait $Name | Out-Null

    $exit_code = docker inspect $Name --format='{{.State.ExitCode}}' 2>$null
    $csv_lines = 0
    if (Test-Path $csv_path) {
        $csv_lines = (Get-Content $csv_path).Count
    }

    if ($exit_code -eq "0") {
        Write-Host "  DONE: $Name - exit=0  CSV=${csv_lines} lines" -ForegroundColor Green
    }
    else {
        Write-Host "  FAILED: $Name - exit=$exit_code  CSV=${csv_lines} lines" -ForegroundColor Red
        docker logs $Name --tail 30 2>&1 | Out-File "$CODE_PATH\outputs\${Name}_error.log"
    }
    docker rm -f $Name 2>$null | Out-Null
}

# ══════════════════════════════════════════════════════════════════════════════
$startTime = Get-Date
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host " WebAgent-RL+ v2 - Full Ablation Suite" -ForegroundColor Cyan
Write-Host " Start: $startTime" -ForegroundColor Cyan
Write-Host " Estimated: ~60 hours (5 stages)" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# Stage 1: full_v2_s42 (LLM) + no_hier_v2_s2 (no LLM)
Write-Host "`n>>> STAGE 1/5: full_v2_s42 (LLM) + no_hier_v2_s2 (no LLM)" -ForegroundColor Magenta
Start-Run -Name "full_v2_s42" -Curriculum "true" -RewardFusion "true" -Hierarchy "true" -UseLlm "true" -Seed 42 -Display ":99"
Start-Run -Name "no_hier_v2_s2" -Curriculum "true" -RewardFusion "true" -Hierarchy "false" -UseLlm "false" -Seed 2 -Display ":98"
Wait-Run "no_hier_v2_s2"
Wait-Run "full_v2_s42"

# Stage 2: no_curr_v2_s2 (LLM) + no_hier_v2_s3 (no LLM)
Write-Host "`n>>> STAGE 2/5: no_curr_v2_s2 (LLM) + no_hier_v2_s3 (no LLM)" -ForegroundColor Magenta
Start-Run -Name "no_curr_v2_s2" -Curriculum "false" -RewardFusion "true" -Hierarchy "true" -UseLlm "true" -Seed 2 -Display ":99"
Start-Run -Name "no_hier_v2_s3" -Curriculum "true" -RewardFusion "true" -Hierarchy "false" -UseLlm "false" -Seed 3 -Display ":98"
Wait-Run "no_hier_v2_s3"
Wait-Run "no_curr_v2_s2"

# Stage 3: no_curr_v2_s3 (LLM) + baseline_v2_s2 (no LLM)
Write-Host "`n>>> STAGE 3/5: no_curr_v2_s3 (LLM) + baseline_v2_s2 (no LLM)" -ForegroundColor Magenta
Start-Run -Name "no_curr_v2_s3" -Curriculum "false" -RewardFusion "true" -Hierarchy "true" -UseLlm "true" -Seed 3 -Display ":99"
Start-Run -Name "baseline_v2_s2" -Curriculum "false" -RewardFusion "false" -Hierarchy "false" -UseLlm "false" -Seed 2 -Display ":98"
Wait-Run "baseline_v2_s2"
Wait-Run "no_curr_v2_s3"

# Stage 4: no_rf_v2_s2 (LLM) + baseline_v2_s3 (no LLM)
Write-Host "`n>>> STAGE 4/5: no_rf_v2_s2 (LLM) + baseline_v2_s3 (no LLM)" -ForegroundColor Magenta
Start-Run -Name "no_rf_v2_s2" -Curriculum "true" -RewardFusion "false" -Hierarchy "true" -UseLlm "true" -Seed 2 -Display ":99"
Start-Run -Name "baseline_v2_s3" -Curriculum "false" -RewardFusion "false" -Hierarchy "false" -UseLlm "false" -Seed 3 -Display ":98"
Wait-Run "baseline_v2_s3"
Wait-Run "no_rf_v2_s2"

# Stage 5: no_rf_v2_s3 (LLM solo)
Write-Host "`n>>> STAGE 5/5: no_rf_v2_s3 (LLM solo)" -ForegroundColor Magenta
Start-Run -Name "no_rf_v2_s3" -Curriculum "true" -RewardFusion "false" -Hierarchy "true" -UseLlm "true" -Seed 3 -Display ":99"
Wait-Run "no_rf_v2_s3"

# Summary
$endTime = Get-Date
$elapsed = $endTime - $startTime
Write-Host "`n========================================" -ForegroundColor Green
Write-Host " ALL DONE!" -ForegroundColor Green
Write-Host " Elapsed: $([math]::Round($elapsed.TotalHours, 1)) hours" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

Write-Host "`nCSV Summary:" -ForegroundColor Cyan
$csvFiles = @("full_v2_s42", "no_curr_v2_s2", "no_curr_v2_s3", "no_rf_v2_s2", "no_rf_v2_s3", "no_hier_v2_s2", "no_hier_v2_s3", "baseline_v2_s2", "baseline_v2_s3")
foreach ($f in $csvFiles) {
    $path = "$CODE_PATH\outputs\$f.csv"
    if (Test-Path $path) {
        $lines = (Get-Content $path).Count
        Write-Host "  ${f}: $lines lines" -ForegroundColor White
    }
    else {
        Write-Host "  ${f}: NOT FOUND" -ForegroundColor Red
    }
}
