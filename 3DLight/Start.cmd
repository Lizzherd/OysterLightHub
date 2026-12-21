@echo off
setlocal
set "OYSTER_HOME=%~dp0"
where.exe node.exe >nul 2>nul
if errorlevel 1 goto bundled
node.exe "%OYSTER_HOME%server.js" --open
exit /b %errorlevel%
:bundled
powershell.exe -NoProfile -Command "$node=Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*' | ForEach-Object { Join-Path $_.InstallLocation 'dependencies\node\bin\node.exe' } | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1; if (-not $node) { Write-Error 'Node.js 20+ required. You can use index.html offline.'; exit 1 }; & $node (Join-Path $env:OYSTER_HOME 'server.js') '--open'; exit $LASTEXITCODE"
if errorlevel 1 pause
