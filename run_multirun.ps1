# run_multirun.ps1
# Ablation runs: 4 configs x 3 seeds = 12 runs

Set-Location C:\DIPLOM\webagent_rl_plus

$configs = @(
    @{ seed=1; name="no_curr_s1";  extra="use_curriculum=false" },
    @{ seed=1; name="no_rf_s1";    extra="use_reward_fusion=false" },
    @{ seed=1; name="no_hier_s1";  extra="use_hierarchy=false use_llm=false" },
    @{ seed=1; name="baseline_s1"; extra="use_curriculum=false use_reward_fusion=false use_hierarchy=false use_llm=false" },
    @{ seed=2; name="no_curr_s2";  extra="use_curriculum=false" },
    @{ seed=2; name="no_rf_s2";    extra="use_reward_fusion=false" },
    @{ seed=2; name="no_hier_s2";  extra="use_hierarchy=false use_llm=false" },
    @{ seed=2; name="baseline_s2"; extra="use_curriculum=false use_reward_fusion=false use_hierarchy=false use_llm=false" },
    @{ seed=3; name="no_curr_s3";  extra="use_curriculum=false" },
    @{ seed=3; name="no_rf_s3";    extra="use_reward_fusion=false" },
    @{ seed=3; name="no_hier_s3";  extra="use_hierarchy=false use_llm=false" },
    @{ seed=3; name="baseline_s3"; extra="use_curriculum=false use_reward_fusion=false use_hierarchy=false use_llm=false" }
)

$total = $configs.Count
$i = 0

foreach ($cfg in $configs) {
    $i++
    $name  = $cfg.name
    $seed  = $cfg.seed
    $extra = $cfg.extra

    Write-Host ""
    Write-Host "[$i/$total] Run: $name  (seed=$seed)" -ForegroundColor Cyan
    Write-Host (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")

    $csv_path = "outputs\$name.csv"
    if (Test-Path $csv_path) {
        $lines = (Get-Content $csv_path).Count
        if ($lines -gt 10) {
            Write-Host "  SKIP: $csv_path already exists ($lines lines)" -ForegroundColor Yellow
            continue
        }
    }

    docker compose down 2>$null
    Start-Sleep -Seconds 5

    $args_list = @("train_miniwob.py", "--config-name", "multirun", "seed=$seed", "+run_name=$name")
    if ($extra -ne "") {
        foreach ($arg in $extra.Split(" ")) { $args_list += $arg }
    }

    Write-Host "  CMD: python $($args_list -join ' ')" -ForegroundColor Gray
    docker compose run --rm agent python @args_list

    $exit_code = $LASTEXITCODE
    if ($exit_code -eq 0) {
        Write-Host "  OK: $name done" -ForegroundColor Green
    } else {
        Write-Host "  ERROR: $name failed (exit=$exit_code)" -ForegroundColor Red
    }
    Start-Sleep -Seconds 30
}

Write-Host ""
Write-Host "All $total runs done!" -ForegroundColor Green
