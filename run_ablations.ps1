# run_ablations.ps1 -- MiniWoB ablation top-up on Windows + Docker Desktop.
# Runs ONLY the missing/short configs, fresh, up to 50k steps, sequentially.
# Guards: GPU pin, 1 browser, output to C:\DIPLOM, docker log rotation,
#         /tmp in RAM, disk watchdog, skip already-complete runs.
# ASCII-only on purpose (avoids PowerShell 5.1 encoding issues).
# Run:  powershell -ExecutionPolicy Bypass -File run_ablations.ps1

# ----- PARAMS (edit here) ---------------------------------------------------
$BASE        = "C:/DIPLOM/webagent_rl_plus"               # working dir (has outputs)
$MODEL_HOST  = "C:/DIPLOM/models/Qwen2.5-7B-Instruct"     # downloaded model
$MODEL_CONT  = "/models/Qwen2.5-7B-Instruct"              # path inside container
$AGENT       = "1vmc1/webagent_rl_plus-agent:latest"
$SERVER      = "webagent_rl_plus-miniwob_server:latest"
$SRV_BUILD   = "$BASE/docker/miniwob_server"              # server Dockerfile dir
$NET         = "webnet_ablation"
$STEPS       = 50000                                      # horizon for top-up
$DISK_MIN_GB = 3                                          # watchdog fires only if disk truly ends
$COMPLETE_AT = 45000                                      # CSV with env_steps>= is treated as done
# ----------------------------------------------------------------------------

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path "$BASE/outputs","$BASE/checkpoints","$BASE/logs" | Out-Null

function Fail($m) { Write-Host "[STOP] $m" -ForegroundColor Red; exit 1 }

# ----- preflight ------------------------------------------------------------
Write-Host "[preflight] checks..." -ForegroundColor Cyan
docker info *> $null
if ($LASTEXITCODE -ne 0) { Fail "Docker is not running. Open Docker Desktop and wait for Running." }
if (-not (Test-Path $MODEL_HOST)) { Fail "Model not found: $MODEL_HOST (fix `$MODEL_HOST)" }
if (-not (docker images -q $AGENT)) { Fail "Agent image missing: $AGENT" }

$cFree = [math]::Floor((Get-PSDrive C).Free/1GB)
Write-Host "[preflight] free C:=${cFree}G (info only, not blocking)"

# ----- build server image if missing ----------------------------------------
if (-not (docker images -q $SERVER)) {
  Write-Host "[setup] server image missing -- building from $SRV_BUILD ..." -ForegroundColor Cyan
  docker build -t $SERVER $SRV_BUILD
  if ($LASTEXITCODE -ne 0) { Fail "Server build failed. If 'cannot allocate memory' -- raise memory in .wslconfig." }
}

# ----- network + server ------------------------------------------------------
docker network create $NET *> $null
docker rm -f miniwob-server *> $null
Write-Host "[setup] starting miniwob-server"
docker run -d --rm --name miniwob-server --network $NET --log-opt max-size=10m --log-opt max-file=2 --memory=512m --cpus=1 $SERVER | Out-Null
Start-Sleep -Seconds 3

# ----- auto-pick a working MINIWOB_URL (avoid silent 404) --------------------
$candidates = @(
  "http://miniwob-server:8080/miniwob/html/miniwob/",
  "http://miniwob-server:8080/html/miniwob/",
  "http://miniwob-server:8080/miniwob-plusplus/html/miniwob/"
)
$MINIWOB_URL = $null
foreach ($u in $candidates) {
  $probe = "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('${u}',timeout=5).status==200 else 1)"
  docker run --rm --network $NET $SERVER python -c $probe *> $null
  if ($LASTEXITCODE -eq 0) { $MINIWOB_URL = $u; break }
}
if (-not $MINIWOB_URL) { Fail "No task path returned 200 -- server serves wrong dir. Check /miniwob layout in the server image." }
Write-Host "[setup] working MINIWOB_URL = $MINIWOB_URL" -ForegroundColor Green

# ----- disk watchdog (background) --------------------------------------------
$watch = Start-Job -ScriptBlock {
  param($min)
  while ($true) {
    $c = [math]::Floor((Get-PSDrive C).Free/1GB)
    if ($c -lt $min) { docker stop agent_run 2>$null }
    Start-Sleep -Seconds 20
  }
} -ArgumentList $DISK_MIN_GB

function Cleanup {
  Write-Host "[cleanup] stopping server/watchdog (network left in place)"
  docker stop agent_run *> $null
  docker rm -f miniwob-server *> $null
  if ($watch) { Stop-Job $watch *> $null; Remove-Job $watch *> $null }
}

# ----- run list: ONLY missing + short ----------------------------------------
# use_llm=false for no_hier/baseline (works around the unwired use_hierarchy flag)
$runs = @(
  @{ n = "baseline_s1"; ov = "seed=1 use_curriculum=false use_reward_fusion=false use_hierarchy=false use_llm=false" }
  @{ n = "baseline_s3"; ov = "seed=3 use_curriculum=false use_reward_fusion=false use_hierarchy=false use_llm=false" }
  @{ n = "no_curr_s1";  ov = "seed=1 use_curriculum=false use_reward_fusion=true use_hierarchy=true use_llm=true" }
  @{ n = "no_curr_s3";  ov = "seed=3 use_curriculum=false use_reward_fusion=true use_hierarchy=true use_llm=true" }
  @{ n = "no_rf_s1";    ov = "seed=1 use_curriculum=true use_reward_fusion=false use_hierarchy=true use_llm=true" }
  @{ n = "no_rf_s2";    ov = "seed=2 use_curriculum=true use_reward_fusion=false use_hierarchy=true use_llm=true" }
  @{ n = "no_rf_s3";    ov = "seed=3 use_curriculum=true use_reward_fusion=false use_hierarchy=true use_llm=true" }
)

try {
  foreach ($r in $runs) {
    $name = $r.n
    $ov = $r.ov
    $csv = "$BASE/outputs/$name.csv"

    if (Test-Path $csv) {
      $last = (Get-Content $csv -Tail 1) -split ','
      if ($last.Count -ge 2 -and [int]($last[1].Trim()) -ge $COMPLETE_AT) {
        Write-Host ">>> [$name] already done (env_steps=$($last[1])) -- skip" -ForegroundColor DarkGray
        continue
      }
    }

    Write-Host ">>> [$name] start $(Get-Date -Format HH:mm:ss) | $ov" -ForegroundColor Cyan
    docker rm -f agent_run *> $null

    $inner = "rm -f /tmp/.X99-lock; mkdir -p /tmp/.X11-unix && chmod 1777 /tmp/.X11-unix; Xvfb :99 -screen 0 1280x1024x24 -ac >/dev/null 2>&1 & sleep 2; exec python train_miniwob.py --config-name multirun run_name=$name n_parallel_envs=1 ppo.total_env_steps=$STEPS curriculum.db_path=outputs/curr_$name.db llm.model_name=$MODEL_CONT $ov"

    $runArgs = @(
      "run","--rm","--init","--name","agent_run","--network",$NET,
      "--gpus","all",
      "--pids-limit","2048",
      "-e","MINIWOB_URL=$MINIWOB_URL",
      "--shm-size=2g",
      "--tmpfs","/tmp:rw,exec,nosuid,size=2g",
      "--memory=18g","--cpus=8",
      "--log-opt","max-size=20m","--log-opt","max-file=3",
      "-v",("{0}:{1}:ro" -f $MODEL_HOST,$MODEL_CONT),
      "-v",("{0}/outputs:/workspace/webagent_rl_plus/outputs" -f $BASE),
      "-v",("{0}/checkpoints:/workspace/webagent_rl_plus/checkpoints" -f $BASE),
      "-v",("{0}/logs:/workspace/webagent_rl_plus/logs" -f $BASE),
      "--entrypoint","bash",
      $AGENT,"-c",$inner
    )

    docker @runArgs 2>&1 | Tee-Object -FilePath "$BASE/logs/$name.log"
    if ($LASTEXITCODE -ne 0) {
      Write-Host "!!! [$name] FAILED (rc=$LASTEXITCODE) -- see $BASE/logs/$name.log" -ForegroundColor Red
    } else {
      Write-Host "<<< [$name] done $(Get-Date -Format HH:mm:ss)" -ForegroundColor Green
    }
  }
}
finally {
  Cleanup
}

Write-Host "=== Done. CSV -> $BASE/outputs, checkpoints -> $BASE/checkpoints, logs -> $BASE/logs ===" -ForegroundColor Green
