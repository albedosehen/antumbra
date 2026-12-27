# Tests for antumbra-capture.ps1's report of a turn's end. No Antumbra needed:
# the surface is a listener in this process that records what it was sent.
#
#   pwsh -NoProfile -File scripts/hooks/tests/capture.ps1
$ErrorActionPreference = 'Stop'
$hook = if ($env:ANTUMBRA_TEST_HOOK) { $env:ANTUMBRA_TEST_HOOK } else { Join-Path $PSScriptRoot '..' 'antumbra-capture.ps1' }
$work = Join-Path ([System.IO.Path]::GetTempPath()) ("antumbra-capture-test-" + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
$script:failed = 0

function Check([string]$What, [bool]$Holds) {
    if ($Holds) { Write-Output "  ok    $What" } else { Write-Output "  FAIL  $What"; $script:failed = 1 }
}

# Whether `$Out` is the reminder as the agent is given it at the end of a turn:
# feedback that keeps the turn going, and no block, which an agent reports to
# its user as a hook that failed.
function Reminds([string]$Out) {
    if (-not $Out) { return $false }
    try { $answer = $Out | ConvertFrom-Json } catch { return $false }
    $given = $answer.hookSpecificOutput
    return ($null -ne $given) -and ($given.hookEventName -eq 'Stop') -and
        ([string]$given.additionalContext -match 'store_memory') -and
        -not ($answer.PSObject.Properties.Name -contains 'decision')
}

# --- a surface that records each request body and answers {} -------------------
$request = Join-Path $work 'request.json'
$port = Get-Random -Minimum 20000 -Maximum 40000
$url = "http://127.0.0.1:$port"
$listener = [System.Net.HttpListener]::new()
$listener.Prefixes.Add("$url/")
$listener.Start()
$null = Start-ThreadJob -ArgumentList $listener, $request -ScriptBlock {
    param($listener, $requestFile)
    try {
        while ($listener.IsListening) {
            $call = $listener.GetContext()
            $reader = [System.IO.StreamReader]::new($call.Request.InputStream)
            [System.IO.File]::WriteAllText($requestFile, $reader.ReadToEnd())
            [System.IO.File]::WriteAllText("$requestFile.host", [string]$call.Request.Headers['X-Antumbra-Host'])
            $bytes = [System.Text.Encoding]::UTF8.GetBytes('{}')
            $call.Response.ContentType = 'application/json'
            try {
                $call.Response.OutputStream.Write($bytes, 0, $bytes.Length)
                $call.Response.Close()
            } catch { }
        }
    } catch { }
}
$up = $false
foreach ($attempt in 1..50) {
    try { Invoke-RestMethod -Method Post -Uri "$url/mcp/call" -Body '{}' -TimeoutSec 1 | Out-Null; $up = $true; break }
    catch { Start-Sleep -Milliseconds 100 }
}
if (-not $up) { Write-Output 'the test surface did not start'; exit 2 }

$env:ANTUMBRA_URL = $url
$env:ANTUMBRA_TOKEN = 'test-token'
$run = Join-Path $work 'run'
New-Item -ItemType Directory -Path $run | Out-Null
$env:XDG_RUNTIME_DIR = $run
$runners = @('pwsh')
if ($IsWindows -and (Get-Command powershell -ErrorAction SilentlyContinue)) { $runners += 'powershell' }

function Invoke-Hook([hashtable]$Payload) {
    Remove-Item $request -ErrorAction SilentlyContinue
    $json = $Payload | ConvertTo-Json -Compress
    return ($json | & $script:runner -NoProfile -NonInteractive -File $hook | Out-String).Trim()
}

foreach ($script:runner in $runners) {
    Write-Output "--- under $script:runner"
    $session = 'capture-test-' + [System.Guid]::NewGuid().ToString('N')

    Write-Output 'the end of a turn'
    $out = Invoke-Hook @{ session_id = $session; prompt_id = 'p1'; hook_event_name = 'Stop'; last_assistant_message = 'deployed it blue green' }
    Check 'reminds the agent to save, as feedback and not as a block' (Reminds $out)
    $sent = if (Test-Path $request) { Get-Content -Raw $request | ConvertFrom-Json } else { $null }
    Check 'reports the turn to the server' ($sent -and $sent.tool -eq 'observe_turn')
    Check 'with its session, turn and answer' ($sent -and $sent.arguments.session -eq $session -and $sent.arguments.turn -eq 'p1' -and $sent.arguments.text -eq 'deployed it blue green')

    Write-Output 'the end of a turn on a named machine'
    $env:ANTUMBRA_HOST_ID = 'windows'
    $null = Invoke-Hook @{ session_id = "$session-h"; prompt_id = 'p2'; hook_event_name = 'Stop'; last_assistant_message = 'done' }
    Remove-Item Env:ANTUMBRA_HOST_ID
    Check 'names the machine as the MCP client does' ((Get-Content -Raw "$request.host") -eq 'windows')
    Remove-Item (Join-Path $run "antumbra-capture-Stop-$session-h") -ErrorAction SilentlyContinue

    Write-Output 'the stop after the nudge'
    $out = Invoke-Hook @{ session_id = $session; prompt_id = 'p1'; hook_event_name = 'Stop'; last_assistant_message = 'saved' }
    Check 'is silent and reports nothing again' (($out -eq '') -and -not (Test-Path $request))

    Write-Output 'a session nudged a moment ago'
    $out = Invoke-Hook @{ session_id = $session; prompt_id = 'p3'; hook_event_name = 'Stop'; last_assistant_message = 'waiting on a build' }
    Check 'is let stop without another nudge' ($out -eq '')
    $sent = if (Test-Path $request) { Get-Content -Raw $request | ConvertFrom-Json } else { $null }
    Check 'and the end of its turn is still reported' ($sent -and $sent.arguments.text -eq 'waiting on a build')
    $env:ANTUMBRA_CAPTURE_EVERY_SECS = '0'
    $out = Invoke-Hook @{ session_id = $session; prompt_id = 'p4'; hook_event_name = 'Stop'; last_assistant_message = 'more' }
    Check 'unless the interval is set to none, which nudges every turn' (Reminds $out)
    Remove-Item (Join-Path $run "antumbra-capture-Stop-$session") -ErrorAction SilentlyContinue

    Write-Output 'for an agent that reads only a block'
    $env:ANTUMBRA_CAPTURE_NUDGE = 'block'
    $out = Invoke-Hook @{ session_id = "$session-b"; hook_event_name = 'Stop' }
    Remove-Item Env:ANTUMBRA_CAPTURE_NUDGE
    $answer = $out | ConvertFrom-Json
    Check 'the reminder is the block it was' (($answer.decision -eq 'block') -and ([string]$answer.reason -match 'store_memory') -and -not ($answer.PSObject.Properties.Name -contains 'hookSpecificOutput'))
    Remove-Item (Join-Path $run "antumbra-capture-Stop-$session-b") -ErrorAction SilentlyContinue

    Write-Output 'for an agent that shows the reminder to its user'
    $env:ANTUMBRA_CAPTURE_REMINDER = 'brief'
    $out = Invoke-Hook @{ session_id = "$session-c"; hook_event_name = 'Stop' }
    Remove-Item Env:ANTUMBRA_CAPTURE_REMINDER
    Check 'the reminder is still one' (Reminds $out)
    $said = [string]($out | ConvertFrom-Json).hookSpecificOutput.additionalContext
    Check 'and says what to do in a few lines' (($said.Length -lt 600) -and ($said -match 'store_memory') -and ($said -match 'record_behavior'))
    Remove-Item (Join-Path $run "antumbra-capture-Stop-$session-c") -ErrorAction SilentlyContinue

    Write-Output 'a turn that saved as it went'
    $transcript = Join-Path $work "transcript-$session.jsonl"
    Set-Content -LiteralPath $transcript -Value '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t1","name":"mcp__antumbra__store_memory","input":{}}]}}'
    $out = Invoke-Hook @{ session_id = "$session-s"; hook_event_name = 'Stop'; last_assistant_message = 'saved it'; transcript_path = $transcript }
    Check 'is not stopped to save again' ($out -eq '')
    Check 'and the end of its turn is still reported' (Test-Path $request)
    # With no interval, so only what the transcript holds decides.
    $env:ANTUMBRA_CAPTURE_EVERY_SECS = '0'
    $out = Invoke-Hook @{ session_id = "$session-s"; hook_event_name = 'Stop'; last_assistant_message = 'nothing new'; transcript_path = $transcript }
    Check 'the save is not counted a second time' (Reminds $out)
    Remove-Item (Join-Path $run "antumbra-capture-Stop-$session-s") -ErrorAction SilentlyContinue
    Add-Content -LiteralPath $transcript -Value '{"type":"assistant","message":{"content":[{"type":"tool_use","id":"t1","name":"mcp__antumbra__record_behavior","input":{}}]}}'
    $out = Invoke-Hook @{ session_id = "$session-s"; hook_event_name = 'Stop'; last_assistant_message = 'recorded one'; transcript_path = $transcript }
    Check 'a recorded behavior counts as a save' ($out -eq '')
    Set-Content -LiteralPath $transcript -Value '{"type":"user","message":{"content":[{"type":"tool_result","content":"{\"name\": \"mcp__antumbra__store_memory\"}"}]}}'
    $out = Invoke-Hook @{ session_id = "$session-q"; hook_event_name = 'Stop'; last_assistant_message = 'looked a tool up'; transcript_path = $transcript }
    Check 'a tool only named inside a result does not' (Reminds $out)

    # Antigravity's own line for a call of an MCP tool.
    Set-Content -LiteralPath $transcript -Value '{"type":"PLANNER_RESPONSE","tool_calls":[{"name":"call_mcp_tool","args":{"Arguments":"{}","ServerName":"\"antumbra_antumbra\"","ToolName":"\"store_memory\""}}]}'
    $out = Invoke-Hook @{ session_id = "$session-g"; hook_event_name = 'Stop'; last_assistant_message = 'saved it'; transcript_path = $transcript }
    Check 'a save through Antigravity counts as one' ($out -eq '')
    Set-Content -LiteralPath $transcript -Value '{"type":"GENERIC","content":"{\"ToolName\":\"store_memory\"}"}'
    $out = Invoke-Hook @{ session_id = "$session-g2"; hook_event_name = 'Stop'; last_assistant_message = 'looked'; transcript_path = $transcript }
    Check 'and one only quoted in a result does not' (Reminds $out)
    Remove-Item (Join-Path $run "antumbra-capture-Stop-$session-g2") -ErrorAction SilentlyContinue

    Write-Output 'a reminded turn the user cancelled'
    # `antumbra hook` tells the script of it as a stop the reminder caused.
    $null = Invoke-Hook @{ session_id = "$session-x"; hook_event_name = 'Stop'; last_assistant_message = 'one' }
    $out = Invoke-Hook @{ session_id = "$session-x"; hook_event_name = 'Stop'; stop_hook_active = $true }
    Check 'is reported to nobody' (($out -eq '') -and -not (Test-Path $request))
    $out = Invoke-Hook @{ session_id = "$session-x"; hook_event_name = 'Stop'; last_assistant_message = 'two' }
    Check 'and the turn after it is reported and reminded' ((Test-Path $request) -and (Reminds $out))
    Remove-Item (Join-Path $run "antumbra-capture-Stop-$session-x") -ErrorAction SilentlyContinue

    Write-Output 'a stop the nudge itself caused'
    $out = Invoke-Hook @{ session_id = "$session-a"; hook_event_name = 'Stop'; stop_hook_active = $true; last_assistant_message = 'saved' }
    Check 'goes through, with no sentinel left to say so' ($out -eq '')
    Remove-Item Env:ANTUMBRA_CAPTURE_EVERY_SECS

    Write-Output 'a compaction'
    # A block here would stop the compaction, and fail the request of an agent
    # that needed it to get under its context limit. $session was reminded a
    # moment ago, at the end of a turn above.
    $out = Invoke-Hook @{ session_id = $session; hook_event_name = 'PreCompact' }
    Check 'reports no turn' (-not (Test-Path $request))
    Check 'is not blocked: the answer is plain text, with no decision in it' (($out -ne '') -and ($out -notmatch '"decision"') -and -not $out.StartsWith('{'))
    Check 'says what the summary is to keep' (($out -match 'Not yet stored in Antumbra') -and ($out -match 'store_memory'))
    Check 'and leaves no sentinel' (-not (Test-Path (Join-Path $run "antumbra-capture-PreCompact-$session")))
    $out = Invoke-Hook @{ session_id = $session; hook_event_name = 'Stop'; last_assistant_message = 'carried on' }
    Check 'the turn that ends after it is reminded, though one was a moment ago' (Reminds $out)
    Remove-Item (Join-Path $run "antumbra-capture-Stop-$session") -ErrorAction SilentlyContinue
    $out = Invoke-Hook @{ session_id = "$session-c"; hook_event_name = 'PreCompact' }
    Check 'a session this hook has not seen is answered the same' ($out -match 'Not yet stored in Antumbra')

    Write-Output 'with no runtime directory named'
    # As a Windows session runs it: the state goes under the user's local data.
    $local = Join-Path $work "local-$script:runner"
    $kept = @{ xdg = $env:XDG_RUNTIME_DIR; local = $env:LOCALAPPDATA }
    Remove-Item Env:XDG_RUNTIME_DIR
    $env:LOCALAPPDATA = $local
    $out = Invoke-Hook @{ session_id = "$session-w"; hook_event_name = 'Stop' }
    Check 'still nudges' (Reminds $out)
    $own = Join-Path (Join-Path $local 'antumbra') 'run'
    Check 'and keeps its sentinel under the local data directory' (Test-Path (Join-Path $own "antumbra-capture-Stop-$session-w"))
    $out = Invoke-Hook @{ session_id = "$session-w"; hook_event_name = 'Stop' }
    Check 'so the stop after it goes through' ($out -eq '')
    $env:XDG_RUNTIME_DIR = $kept.xdg
    $env:LOCALAPPDATA = $kept.local

    Write-Output 'a hostile session id'
    Get-ChildItem $run -Filter 'antumbra-capture-*' | Remove-Item -Force
    $out = Invoke-Hook @{ session_id = '../../x y'; hook_event_name = 'Stop'; last_assistant_message = 'x' }
    Check 'is handled like any other' (Reminds $out)
    $own = @('antumbra-capture-Stop-xy', 'antumbra-capture-state-xy')
    Check 'names its files from the id cut to [A-Za-z0-9_-], under the runtime directory' ((Test-Path (Join-Path $run $own[0])) -and (Test-Path (Join-Path $run $own[1])))
    $others = @(Get-ChildItem $run | Where-Object { $_.Name -notin $own })
    Check 'and touches nothing else' (($others.Count -eq 0) -and -not (Test-Path (Join-Path $work 'x y')))
    Get-ChildItem $run -Filter 'antumbra-capture-*' | Remove-Item -Force

    Write-Output 'an event this hook does not speak on'
    $out = Invoke-Hook @{ session_id = "$session-e"; hook_event_name = 'Stop/../z'; last_assistant_message = 'x' }
    Check 'says nothing and reports nothing' (($out -eq '') -and -not (Test-Path $request))
    Check 'and writes nothing' (@(Get-ChildItem $run).Count -eq 0)
}

$listener.Stop()
Get-Job | Remove-Job -Force
Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
if ($script:failed -eq 0) { Write-Output 'all passed'; exit 0 } else { Write-Output 'FAILED'; exit 1 }
