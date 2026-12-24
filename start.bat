@echo off
setlocal
cd /d "%~dp0"
title Tachyscribe

rem [tachyscribe] Windows launcher: double-click to start the server and open the web client.
rem First run downloads the models (needs Python 3); after that Python is not needed.
rem Optional: start.bat all  - also download and load fr-de and pl-cs-sk.
rem If ports 8081 / 8090 are busy, the next free ones are taken automatically.

set "EXE="
if exist "tachyscribe.exe" set "EXE=tachyscribe.exe"
if not defined EXE if exist "build\cm\tachyscribe.exe" set "EXE=build\cm\tachyscribe.exe"
if not defined EXE if exist "build\tachyscribe.exe" set "EXE=build\tachyscribe.exe"
if not defined EXE (
  echo Tachyscribe.exe not found. Unpack the whole release archive and run start.bat from its folder.
  pause
  exit /b 1
)

set "MORE="
set "NEEDALL="
if /i "%~1"=="all" (
  set "MORE=--models fr-de,pl-cs-sk"
  set "NEEDALL=1"
)

if not exist "models\en-ru-uk.tzf" goto download
if not exist "models\silero_vad.onnx" goto download
if not exist "models\tinylid.bin" goto download
if defined NEEDALL if not exist "models\fr-de.tzf" goto download
if defined NEEDALL if not exist "models\pl-cs-sk.tzf" goto download
goto run

:download
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Models are not downloaded yet, and Python 3 was not found to download them.
  echo Put the model files into the "models" folder yourself:
  echo   en-ru-uk.tzf, silero_vad.onnx, tinylid.bin
  echo Or install Python 3 from https://www.python.org/downloads/ and run start.bat again.
  echo See README.md, section "Quick start".
  pause
  exit /b 1
)
echo Downloading models, this happens only once...
if defined NEEDALL (
  %PY% scripts\get-models.py fr-de pl-cs-sk
) else (
  %PY% scripts\get-models.py
)
if errorlevel 1 (
  echo Could not download the models. Check the network connection and run start.bat again.
  pause
  exit /b 1
)

:run
set "PORT="
for /f %%p in ('powershell -NoProfile -Command "$p=8081; while($true){$l=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,$p); try{$l.Start(); $l.Stop(); break}catch{$p++}}; $p"') do set "PORT=%%p"
set "WEB_PORT="
for /f %%p in ('powershell -NoProfile -Command "$p=8090; while($true){$l=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,$p); try{$l.Start(); $l.Stop(); break}catch{$p++}}; $p"') do set "WEB_PORT=%%p"
if not defined PORT set "PORT=8081"
if not defined WEB_PORT set "WEB_PORT=8090"

if not exist "web\index.html" (
  echo Starting Tachyscribe server. API: http://127.0.0.1:%PORT%
  echo Keep this window open while you work. Close it or press Ctrl+C to stop.
  if not defined TACHYSCRIBE_NO_BROWSER start "" powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){try{Invoke-WebRequest 'http://127.0.0.1:%PORT%/health' -UseBasicParsing -TimeoutSec 1 | Out-Null; break}catch{}; Start-Sleep -Milliseconds 500}; Start-Sleep -Milliseconds 300; Start-Process 'http://127.0.0.1:%PORT%/'"
  "%EXE%" --serve "models\en-ru-uk.tzf" "models\silero_vad.onnx" --http 127.0.0.1:%PORT% %MORE%
) else (
  echo Starting Tachyscribe. The web client will open in your browser: http://127.0.0.1:%WEB_PORT%/
  echo API: http://127.0.0.1:%PORT%/v1/audio/transcriptions
  echo Keep this window open while you work. Close it or press Ctrl+C to stop.
  if not defined TACHYSCRIBE_NO_BROWSER start "" powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 120;$i++){try{Invoke-WebRequest 'http://127.0.0.1:%WEB_PORT%/' -UseBasicParsing -TimeoutSec 1 | Out-Null; break}catch{}; Start-Sleep -Milliseconds 500}; Start-Sleep -Milliseconds 300; Start-Process 'http://127.0.0.1:%WEB_PORT%/'"
  "%EXE%" --serve "models\en-ru-uk.tzf" "models\silero_vad.onnx" --http 127.0.0.1:%PORT% --web web --web-port %WEB_PORT% --web-host 127.0.0.1 %MORE%
)
echo.
echo Server stopped.
pause
