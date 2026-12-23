@echo off
setlocal
set "OYSTER_APOLLO_INSTALL=%~dp0install.py"
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop';$py=$env:OYSTER_PYTHON;if(!$py){$rt=Get-AppxPackage -Name 'OpenAI.CodexPrimaryRuntime*' | Sort-Object Version -Descending | Select-Object -First 1;if($rt){$py=Join-Path $rt.InstallLocation 'dependencies\python\python.exe'}};if($py){& $py -B -X utf8 $env:OYSTER_APOLLO_INSTALL}elseif(Get-Command py.exe -ErrorAction SilentlyContinue){& py.exe -3.12 -B -X utf8 $env:OYSTER_APOLLO_INSTALL}else{& python.exe -B -X utf8 $env:OYSTER_APOLLO_INSTALL};exit $LASTEXITCODE"
if errorlevel 1 (echo Apollo setup failed.) else (echo Apollo is ready. Reload AgPicasso.)
pause
