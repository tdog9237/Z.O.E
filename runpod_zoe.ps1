param(
    [Parameter(Position = 0)]
    [ValidateSet("start", "stop", "status", "watch")]
    [string]$Action = "start"
)

$ErrorActionPreference = "Stop"
$podId = "kxebqco8uyn40k"
$apiUrl = "https://api.runpod.io/graphql"
$browserPidFile = Join-Path $PSScriptRoot ".zoe_runpod_browser.pid"
$watchdogPidFile = Join-Path $PSScriptRoot ".zoe_runpod_watchdog.pid"
$maxSessionSeconds = 3600

if (-not $env:RUNPOD_API_KEY) {
    $secureKey = Read-Host "RunPod API key" -AsSecureString
    $env:RUNPOD_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password
}

function Invoke-RunPodGraphQL {
    param([string]$Query)
    $body = @{ query = $Query } | ConvertTo-Json -Compress
    $response = Invoke-RestMethod -Uri $apiUrl -Method Post `
        -Headers @{ Authorization = "Bearer $env:RUNPOD_API_KEY" } `
        -ContentType "application/json" -Body $body
    if ($response.errors) {
        throw (($response.errors | ConvertTo-Json -Compress))
    }
    return $response.data
}

function Get-ZoePod {
    return (Invoke-RunPodGraphQL @"
{ pod(input: {podId: "$podId"}) {
    id name desiredStatus runtime {
      ports { privatePort publicPort type }
    }
} }
"@).pod
}

function Open-ZoeBrowser {
    param([string]$Url)
    $browser = @(
        "$env:ProgramFiles(x86)\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $browser) {
        Start-Process $Url
        return
    }
    $process = Start-Process -FilePath $browser -ArgumentList "--app=$Url" -PassThru
    Set-Content -LiteralPath $browserPidFile -Value $process.Id
}

function Close-ZoeBrowser {
    if (Test-Path $browserPidFile) {
        $browserPid = [int](Get-Content -LiteralPath $browserPidFile -Raw).Trim()
        $process = Get-Process -Id $browserPid -ErrorAction SilentlyContinue
        if ($process) {
            Stop-Process -Id $browserPid
        }
        Remove-Item -LiteralPath $browserPidFile -Force
    }
}

function Stop-ZoeWatchdog {
    if (Test-Path $watchdogPidFile) {
        $watchdogPid = [int](Get-Content -LiteralPath $watchdogPidFile -Raw).Trim()
        $process = Get-Process -Id $watchdogPid -ErrorAction SilentlyContinue
        if ($process -and $watchdogPid -ne $PID) {
            Stop-Process -Id $watchdogPid
        }
        Remove-Item -LiteralPath $watchdogPidFile -Force
    }
}

function Start-ZoeWatchdog {
    if (Test-Path $watchdogPidFile) {
        $existingPid = [int](Get-Content -LiteralPath $watchdogPidFile -Raw).Trim()
        if (Get-Process -Id $existingPid -ErrorAction SilentlyContinue) {
            return
        }
        Remove-Item -LiteralPath $watchdogPidFile -Force
    }
    $arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" watch"
    $watchdog = Start-Process -FilePath "powershell.exe" `
        -ArgumentList $arguments -WindowStyle Hidden -PassThru
    Set-Content -LiteralPath $watchdogPidFile -Value $watchdog.Id
}

if ($Action -eq "watch") {
    Start-Sleep -Seconds $maxSessionSeconds
    try {
        $pod = Get-ZoePod
        if ($pod.desiredStatus -eq "RUNNING") {
            Invoke-RunPodGraphQL "mutation { podStop(input: {podId: ""$podId""}) { id desiredStatus } }" | Out-Null
        }
        Close-ZoeBrowser
    } finally {
        if (Test-Path $watchdogPidFile) {
            Remove-Item -LiteralPath $watchdogPidFile -Force
        }
    }
    exit 0
}

if ($Action -eq "status") {
    $pod = Get-ZoePod
    $pod | ConvertTo-Json -Depth 6
    exit 0
}

if ($Action -eq "stop") {
    Stop-ZoeWatchdog
    Invoke-RunPodGraphQL "mutation { podStop(input: {podId: ""$podId""}) { id desiredStatus } }" | ConvertTo-Json -Compress
    Close-ZoeBrowser
    Write-Host "Zoe stopped. GPU billing will stop when RunPod reaches TERMINATED."
    exit 0
}

$pod = Get-ZoePod
if ($pod.desiredStatus -ne "RUNNING") {
    Invoke-RunPodGraphQL "mutation { podResume(input: {podId: ""$podId"", gpuCount: 1}) { id desiredStatus } }" | ConvertTo-Json -Compress
}

$url = "https://$podId-5001.proxy.runpod.net"
for ($attempt = 1; $attempt -le 60; $attempt++) {
    Start-Sleep -Seconds 5
    $pod = Get-ZoePod
    Write-Host ("Status: {0} ({1}/60)" -f $pod.desiredStatus, $attempt)
    if ($pod.desiredStatus -eq "RUNNING") {
        try {
            $health = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5
            if ($health.StatusCode -ge 200 -and $health.StatusCode -lt 500) {
                Open-ZoeBrowser -Url $url
                Start-ZoeWatchdog
                Write-Host "Zoe is ready: $url"
                Write-Host "Automatic 1-hour maximum session timer started."
                exit 0
            }
        } catch {
            # The container may still be installing dependencies or downloading the model.
        }
    }
}

throw "RunPod started, but Zoe did not become reachable within five minutes. Run .\runpod_zoe.ps1 status for details."
