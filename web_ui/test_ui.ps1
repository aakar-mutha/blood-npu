# Checks index.html without a server or a model:
#   1. it loads nothing from elsewhere,
#   2. its scripts parse, and its logic passes test_logic.mjs (both need Node; without it they are skipped),
#   3. every endpoint and field it uses is in blood_infer's source, and the other way round where that matters.
#
# Usage: powershell -ExecutionPolicy Bypass -File web_ui\test_ui.ps1
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$infer = Join-Path (Split-Path -Parent $here) 'blood_infer'
$script:failed = 0

function Read-Text($path) { [IO.File]::ReadAllText($path, [Text.Encoding]::UTF8) }
function Test-That($what, $ok) {
    if ($ok) { Write-Host "  ok   $what" } else { Write-Host "  FAIL $what" -ForegroundColor Red; $script:failed++ }
}
function Show-Warning($what) { Write-Host "  note $what" -ForegroundColor Yellow }

$html = Read-Text (Join-Path $here 'index.html')
$scripts = [regex]::Matches($html, '(?s)<script\b([^>]*)>(.*?)</script>')
$js = ($scripts | ForEach-Object { $_.Groups[2].Value }) -join "`n"
$css = ([regex]::Matches($html, '(?s)<style\b[^>]*>(.*?)</style>') | ForEach-Object { $_.Groups[1].Value }) -join "`n"

Write-Host 'Self-contained'
Test-That 'no <script> has a src' (-not ($scripts | Where-Object { $_.Groups[1].Value -match '\bsrc\s*=' }))
$links = [regex]::Matches($html, '<link\b[^>]*>') | Where-Object { $_.Value -notmatch 'href\s*=\s*["'']data:' }
Test-That 'no <link> leaves the file' (-not $links)
Test-That 'no CSS @import or url()' ($css -notmatch '@import|url\(')
Test-That 'no module imports, importScripts or workers' ($js -notmatch '(?m)^\s*import\s|\bimport\s*\(|importScripts|new\s+Worker')
$markup = [regex]::Replace($html, '(?s)<(script|style)\b.*?</\1>', '')
Test-That 'no other tag loads a URL' ($markup -notmatch '<(img|iframe|object|embed|video|audio|source|base)\b')
Test-That 'a Content-Security-Policy blocks everything else' ($html -match "Content-Security-Policy"" content=""default-src 'none'")
$hosts = [regex]::Matches($js, '[''"`]https?://[\w.\-]+(:\d+)?') | ForEach-Object { $_.Value.Substring(1) } | Sort-Object -Unique
Test-That "the only address in the scripts is the server's ($($hosts -join ', '))" (($hosts -join ',') -eq 'http://127.0.0.1:8080')

Write-Host 'Scripts'
$node = Get-Command node -ErrorAction SilentlyContinue
if ($node) {
    $i = 0
    foreach ($s in $scripts) {
        $i++
        $file = Join-Path ([IO.Path]::GetTempPath()) "blood_ui_$PID`_$i.js"
        try {
            [IO.File]::WriteAllText($file, $s.Groups[2].Value, (New-Object Text.UTF8Encoding $false))
            & $node.Source --check $file
            Test-That "script $i passes node --check" ($LASTEXITCODE -eq 0)
        } finally { if (Test-Path $file) { Remove-Item $file -Force } }
    }
    & $node.Source (Join-Path $here 'test_logic.mjs')
    Test-That 'test_logic.mjs' ($LASTEXITCODE -eq 0)
} else { Show-Warning 'node is not installed: syntax and logic were not checked' }

Write-Host "Matches blood_infer's source"
$openai = Read-Text (Join-Path $infer 'openai.blood')
$server = Read-Text (Join-Path $infer 'server.blood')
$http = Read-Text (Join-Path $infer 'http.blood')
$registry = Read-Text (Join-Path $infer 'registry.blood')

foreach ($p in @(@('/health', 'path == "health"'), @('/v1/models', 'path == "models"'), @('/v1/chat/completions', 'path == "chat/completions"'))) {
    Test-That "endpoint $($p[0])" ($js.Contains('${base}' + $p[0]) -or $js.Contains('${from}' + $p[0])) 
    Test-That "  is routed by server.blood" ($server.Contains($p[1]))
}

# Request fields: what buildRequest sends against what parse_ask and read_params read.
$build = [regex]::Match($js, '(?s)function buildRequest\(.*?\n  }').Value
$sent = @([regex]::Matches($build, "put\('(\w+)'") | ForEach-Object { $_.Groups[1].Value }) +
        @([regex]::Matches($build, '\bb\.(\w+) =') | ForEach-Object { $_.Groups[1].Value }) + @('messages', 'stream', 'stream_options', 'include_usage') | Sort-Object -Unique
Test-That "the request fields were found ($($sent.Count))" ($sent.Count -ge 17)
foreach ($f in $sent) {
    $read = $openai -match "(field|read_count|read_real|read_flag|read_choice)\(\w+, ""$f"""
    if ($f -eq 'fp16' -and -not $read) { Show-Warning 'fp16 is sent, but openai.blood does not read it: the server ignores the toggle (the page says so)' }
    else {
        Test-That "request field $f" $read
        if ($f -eq 'fp16') { Test-That '  the page no longer says fp16 is ignored' (-not $js.Contains('pass it on yet')) }
    }
}
foreach ($pair in @(@('BACKENDS', 'cpu', 'gpu', 'hybrid', 'tri'), @('KV_QUANTS', 'f16', 'q8'))) {
    $list = [regex]::Match($openai, "$($pair[0]): \[str; \d\] = \[(.*?)\]").Groups[1].Value
    $ours = ($pair[1..9] | ForEach-Object { """$_""" }) -join ', '
    Test-That "$($pair[0]) is $ours" ($list -eq $ours)
    foreach ($v in $pair[1..9]) { Test-That "  the page offers $v" ($js.Contains("id: '$v'")) }
}

# Answer fields: each must be written by the server and read by the page.
$answers = @(
    @{ Name = 'health'; Text = $server; Fields = 'status', 'uptime_s', 'memory', 'free_bytes', 'total_bytes', 'engines', 'models', 'default_model', 'loaded_model', 'id', 'pid', 'warm', 'busy', 'waiting', 'served' }
    @{ Name = 'model'; Text = $server; Fields = 'data', 'id', 'engine', 'quantization', 'size_bytes', 'context_length', 'max_loops', 'ready' }
    @{ Name = 'chunk'; Text = $openai; Fields = 'choices', 'delta', 'message', 'content', 'reasoning_content', 'finish_reason', 'timings', 'usage', 'error', 'code' }
    @{ Name = 'timings'; Text = $openai; Fields = 'load_ms', 'prompt_ms', 'predicted_ms', 'prompt_n', 'cache_n', 'predicted_n', 'predicted_per_second' }
    @{ Name = 'usage'; Text = $openai; Fields = 'prompt_tokens', 'completion_tokens', 'total_tokens' }
)
foreach ($a in $answers) {
    # `reasoning_content` and the timings are written through a variable, so they may stand in plain quotes.
    $missing = $a.Fields | Where-Object { -not ($a.Text.Contains("\""$_\"":") -or $a.Text.Contains("""$_""")) }
    $unread = $a.Fields | Where-Object { $js -notmatch "(\.|\{ ?|, )$_\b" }
    Test-That "$($a.Name) fields are written by the server$(if ($missing) { ": not $($missing -join ', ')" })" (-not $missing)
    Test-That "$($a.Name) fields are read by the page$(if ($unread) { ": not $($unread -join ', ')" })" (-not $unread)
}
Test-That 'engine names puli, dory2 and gguf' ($registry.Contains('.Puli => "puli", .Dory2 => "dory2", .Gguf => "gguf"'))
Test-That 'events are "data: ..." and end with [DONE]' ($http.Contains('"data: $data\n\n"') -and $server.Contains('event("[DONE]")') -and $js.Contains("'[DONE]'"))
Test-That 'any origin may call the server, as file:// needs' ($http.Contains('Access-Control-Allow-Origin: *'))
Test-That 'SPARE is still 1 GiB' ($server.Contains('SPARE: u64 = 1 << 30') -and $js.Contains('SPARE = 2 ** 30'))
if ($server -match 'path == "" \|\| path == "health"' -and $server -notmatch 'text/html') { Show-Warning 'the server answers GET / with its health JSON, so open index.html from disk' }

if ($script:failed) { Write-Host "$($script:failed) checks FAILED." -ForegroundColor Red; exit 1 }
Write-Host 'All checks passed.'
exit 0
