<#
.SYNOPSIS
  Task 11 본 실험 큐 실행기 (학습 / 평가).

.EXAMPLE
  # 학습: 그룹을 순서대로 하나의 큐로, 최대 4개 동시
  powershell -File scripts/run_experiments.ps1 -Group main,reward,lobby-gen,hp-min -Parallel 4
  # 평가: 그룹의 모든 run을 default 로비 1000판 (main·lobby-gen은 로비 변형 4종 추가)
  powershell -File scripts/run_experiments.ps1 -Group main -Mode eval
  # 봇 기준선 5종 평가
  powershell -File scripts/run_experiments.ps1 -Group bots -Mode eval
  # 환경 v2 (TFTRL_ENV_VERSION=2 자동 설정): 학습 4M, 평가는 results/v2/eval에 default 로비 + 경합·증강
  powershell -File scripts/run_experiments.ps1 -Group v2-main -TotalSteps 4000000 -Parallel 5
  powershell -File scripts/run_experiments.ps1 -Group v2-main,v2-bots -Mode eval
  # 환경 v2.1 (TFTRL_ENV_VERSION=3 자동 설정, 출력 runs/v21_main_*, results/v21/eval)
  powershell -File scripts/run_experiments.ps1 -Group v21-main -TotalSteps 4000000 -Parallel 5

  학습 출력: runs/<group>_<algo>_s<seed>_<tag>/ , 콘솔 로그: runs/exp_logs/<name>.log
  평가 출력: results/eval/<run>.csv (default 로비), results/eval/<run>__<lobby>.csv (변형), results/eval/bot_<name>.csv
  이미 model.pt(학습) / csv(평가)가 있으면 건너뛴다(재시작 안전). 실패한 작업은 1회 자동 재시도한다.
  작업마다 runs/exp_logs/jobs.csv에 시작·종료 시각, 시도 번호, 종료 코드를 남긴다.
#>
param(
    [Parameter(Mandatory = $true)]
    [string[]]$Group,   # main, reward, lobby-gen, hp-min, hp-extra, bots, v2-main, v2-bots, v21-main, v21-bots (쉼표로 여러 개)
    [ValidateSet('train', 'eval')]
    [string]$Mode = 'train',
    [int]$Parallel = 4,
    [int]$TotalSteps = 4000000,
    [int]$NEnvs = 8,
    [int]$Games = 1000,
    [int]$EvalSeed = 12345
)
$ErrorActionPreference = 'Stop'
$Group = $Group -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ }   # -File은 "a,b"를 문자열 하나로 넘긴다
foreach ($g in $Group) {
    if ($g -notin 'main', 'reward', 'lobby-gen', 'hp-min', 'hp-extra', 'ppo-mf', 'bots', 'v2-main', 'v2-bots', 'v21-main', 'v21-bots') { throw "unknown group: $g" }
}
$env:PYTHONIOENCODING = 'utf-8'
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force runs/exp_logs, results/eval, results/v2/eval, results/v21/eval | Out-Null
$JobLog = 'runs/exp_logs/jobs.csv'
if (-not (Test-Path $JobLog)) { 'name,mode,attempt,start,end,exit_code,wall_sec' | Out-File $JobLog -Encoding utf8 }

$Variants = @('reroll', 'fourcost', 'fasthv', 'random')

function New-Run($group, $algo, $seed, $tag, $extra, $variants) {
    [pscustomobject]@{ Name = "${group}_${algo}_s${seed}_${tag}"; Algo = $algo; Seed = $seed; Extra = $extra; Variants = $variants }
}

function Get-Runs($g) {
    switch ($g) {
        'main' {
            foreach ($a in 'dqn', 'ppo') { foreach ($s in 0..4) { New-Run $g $a $s 'ranker' @('--reward', 'ranker') $Variants } }
        }
        'reward' {
            foreach ($s in 0..4) { New-Run $g 'dqn' $s 'symmetric' @('--reward', 'symmetric') @() }
        }
        'lobby-gen' {
            foreach ($s in 0..2) { New-Run $g 'dqn' $s 'random' @('--reward', 'ranker', '--lobby', 'random') $Variants }
        }
        'hp-min' {
            foreach ($e in '0.03', '0.05') { foreach ($s in 0..2) { New-Run $g 'ppo' $s "ent$e" @('--reward', 'ranker', '--ent-coef', $e) @() } }
            foreach ($s in 0..2) { New-Run $g 'dqn' $s 'eps0.1' @('--reward', 'ranker', '--eps-decay-frac', '0.1') @() }
        }
        'hp-extra' {
            foreach ($lr in '1e-4', '1e-3') { foreach ($s in 0..2) { New-Run $g 'ppo' $s "lr$lr" @('--reward', 'ranker', '--lr', $lr) @() } }
            foreach ($s in 0..2) { New-Run $g 'dqn' $s 'lr3e-4' @('--reward', 'ranker', '--lr', '3e-4') @() }
            foreach ($s in 0..4) { New-Run $g 'dqn' $s 'ranker_centered' @('--reward', 'ranker_centered') @() }
        }
        'ppo-mf' {  # 확장 B1: 행동 출력 분리 PPO
            foreach ($s in 0..4) { New-Run $g 'ppo_mf' $s 'ranker' @('--reward', 'ranker') @() }
        }
        'v2-main' {  # 환경 v2 (TFTRL_ENV_VERSION=2, 아래 Start-Job1에서 설정): DQN 5시드 먼저, 그다음 PPO 5시드 (v1 main과 같은 4M 스텝)
            foreach ($s in 0..4) { New-Run 'v2_main' 'dqn' $s 'ranker' @('--reward', 'ranker') @() }
            foreach ($s in 0..4) { New-Run 'v2_main' 'ppo' $s 'ranker' @('--reward', 'ranker') @() }
        }
        'v21-main' {  # 환경 v2.1 (TFTRL_ENV_VERSION=3 = v2 + PvE 연패 운영 마스크): v2-main과 같은 설정
            foreach ($s in 0..4) { New-Run 'v21_main' 'dqn' $s 'ranker' @('--reward', 'ranker') @() }
            foreach ($s in 0..4) { New-Run 'v21_main' 'ppo' $s 'ranker' @('--reward', 'ranker') @() }
        }
    }
}

# ---- 작업 목록: Name, Args(python 인자), Done(완료 판정 파일), Cleanup(실패 시 지울 파일)
$jobs = @()
foreach ($g in $Group) {
    if ($Mode -eq 'train') {
        foreach ($r in Get-Runs $g) {
            $out = "runs/$($r.Name)"
            $jobs += [pscustomobject]@{
                Name = $r.Name; Done = "$out/model.pt"; Cleanup = @()
                Args = @('scripts/train.py', '--algo', $r.Algo, '--seed', $r.Seed) + $r.Extra +
                       @('--total-steps', $TotalSteps, '--n-envs', $NEnvs, '--out', $out)
            }
        }
    } elseif ($g -in 'v2-main', 'v2-bots', 'v21-main', 'v21-bots') {
        # 환경 v2/v2.1: default 로비 1000판 + 경합 + 증강, 출력 results/v2/eval 또는 results/v21/eval
        $evalDir = if ($g -like 'v21-*') { 'results/v21/eval' } else { 'results/v2/eval' }
        $policies = if ($g -like '*-bots') {
            foreach ($b in 'reroll', 'fourcost', 'highvalue', 'fasthv', 'random') { [pscustomobject]@{ Tag = "bot_$b"; Policy = "bot:$b" } }  # adaptive_rv2: intervene.run_adaptive (로비 참조 필요)
        } else {
            foreach ($r in Get-Runs $g) { [pscustomobject]@{ Tag = $r.Name; Policy = "runs/$($r.Name)/model.pt" } }
        }
        foreach ($pp in $policies) {
            $csv = "$evalDir/$($pp.Tag).csv"
            $jobs += [pscustomobject]@{
                Name = "eval_$($pp.Tag)"; Done = $csv; Cleanup = @($csv, ($csv -replace '\.csv$', '_decisions.csv'))
                Args = @('scripts/evaluate.py', '--policy', $pp.Policy, '--lobby', 'default', '--games', $Games, '--seed', $EvalSeed, '--out', $csv)
            }
            foreach ($kind in 'contention', 'augments') {
                $kcsv = "$evalDir/$($pp.Tag)__$kind.csv"
                $jobs += [pscustomobject]@{
                    Name = "eval_$($pp.Tag)__$kind"; Done = $kcsv; Cleanup = @($kcsv)
                    Args = @("scripts/eval_$kind.py", '--policy', $pp.Policy, '--lobby', 'default', '--games', $Games, '--seed', $EvalSeed, '--out', $kcsv)
                }
            }
        }
    } elseif ($g -eq 'bots') {
        foreach ($b in 'reroll', 'fourcost', 'highvalue', 'fasthv', 'random') {
            $csv = "results/eval/bot_$b.csv"
            $jobs += [pscustomobject]@{
                Name = "eval_bot_$b"; Done = $csv; Cleanup = @($csv, ($csv -replace '\.csv$', '_decisions.csv'))
                Args = @('scripts/evaluate.py', '--policy', "bot:$b", '--lobby', 'default', '--games', $Games, '--seed', $EvalSeed, '--out', $csv)
            }
        }
    } else {
        foreach ($r in Get-Runs $g) {
            foreach ($lobby in @('default') + $r.Variants) {
                $tag = if ($lobby -eq 'default') { $r.Name } else { "$($r.Name)__$lobby" }
                $csv = "results/eval/$tag.csv"
                $jobs += [pscustomobject]@{
                    Name = "eval_$tag"; Done = $csv; Cleanup = @($csv, ($csv -replace '\.csv$', '_decisions.csv'))
                    Args = @('scripts/evaluate.py', '--policy', "runs/$($r.Name)/model.pt", '--lobby', $lobby, '--games', $Games, '--seed', $EvalSeed, '--out', $csv)
                }
            }
        }
    }
}

# ---- 큐 실행
$queue = [System.Collections.Generic.Queue[object]]::new()
foreach ($j in $jobs) {
    if (Test-Path $j.Done) { Write-Host "skip (done): $($j.Name)" } else { $j | Add-Member Attempt 1; $queue.Enqueue($j) }
}
Write-Host "$($queue.Count) job(s) queued, parallel $Parallel"
$running = @()

function Start-Job1($j) {
    $log = "runs/exp_logs/$($j.Name).log"
    if (Test-Path $log) { Move-Item $log "runs/exp_logs/$($j.Name).try$($j.Attempt - 1).log" -Force -ErrorAction SilentlyContinue }
    # 환경 버전: v2.1 작업(runs/v21_main_*, results/v21/…)은 3, v2 작업(runs/v2_main_*, results/v2/…)은 2, 나머지는 1 (config 기본값 1)
    $ver = if ($j.Done -match '(^|/)(runs/v21_main_|results/v21/)') { '3' } elseif ($j.Done -match '(^|/)(runs/v2_main_|results/v2/)') { '2' } else { '1' }
    $cmd = "set `"TFTRL_ENV_VERSION=$ver`" && uv run python " + (($j.Args | ForEach-Object { "$_" }) -join ' ') + " > `"$log`" 2>&1"
    $p = Start-Process -FilePath cmd.exe -ArgumentList '/c', $cmd -WindowStyle Hidden -PassThru
    Write-Host "$(Get-Date -Format 'MM-dd HH:mm:ss') start  $($j.Name) (attempt $($j.Attempt), pid $($p.Id))"
    [pscustomobject]@{ Job = $j; Proc = $p; Start = Get-Date }
}

while ($queue.Count -gt 0 -or $running.Count -gt 0) {
    while ($running.Count -lt $Parallel -and $queue.Count -gt 0) { $running += Start-Job1 $queue.Dequeue() }
    Start-Sleep -Seconds 20
    $still = @()
    foreach ($r in $running) {
        if (-not $r.Proc.HasExited) { $still += $r; continue }
        $r.Proc.WaitForExit()
        $code = $r.Proc.ExitCode
        $end = Get-Date
        $ok = ($code -eq 0) -and (Test-Path $r.Job.Done)
        $wall = [int]($end - $r.Start).TotalSeconds
        "$($r.Job.Name),$Mode,$($r.Job.Attempt),$($r.Start.ToString('s')),$($end.ToString('s')),$code,$wall" | Out-File $JobLog -Append -Encoding utf8
        Write-Host "$(Get-Date -Format 'MM-dd HH:mm:ss') finish $($r.Job.Name) exit $code ok=$ok (${wall}s)"
        if (-not $ok) {
            foreach ($f in $r.Job.Cleanup) { Remove-Item $f -Force -ErrorAction SilentlyContinue }
            if ($r.Job.Attempt -lt 2) { $r.Job.Attempt = 2; $queue.Enqueue($r.Job) }
            else { Write-Host "FAILED twice: $($r.Job.Name)" }
        }
    }
    $running = $still
}
Write-Host "$(Get-Date -Format 'MM-dd HH:mm:ss') all done: $($Group -join ',') ($Mode)"
