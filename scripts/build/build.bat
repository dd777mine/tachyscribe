@echo off
rem [tachyscribe] build the engine: build\tachyscribe.exe
rem MSVC: already in the "x64 Native Tools" prompt, or found with vswhere
where cl >nul 2>nul && goto :cl
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -products * -latest -property installationPath`) do set VS=%%i
call "%VS%\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
:cl
rem CUDA 12.x: CUDA_PATH_V12_8 from the installer, else CUDA_PATH
if not defined CUDA_PATH_V12_8 set "CUDA_PATH_V12_8=%CUDA_PATH%"
cd /d "%~dp0..\.."
if not exist build mkdir build
cl /nologo /c /utf-8 /O2 /EHsc /MT /std:c++17 src\http.cpp /Fobuild\http.obj || exit /b 1
"%CUDA_PATH_V12_8%\bin\nvcc.exe" -O3 -std=c++17 -arch=sm_75 --threads 0 -use_fast_math -diag-suppress=128 -Xcompiler "/utf-8 /O2 /arch:AVX2 /EHsc /wd4819" %XFLAGS% src\main.cu build\http.obj -o build\tachyscribe%SUF%.exe
if errorlevel 1 exit /b 1
if not "%SUF%"=="" goto :eof
rem [tachyscribe] client of the server: build\tachyscribe-cli.exe
cl /nologo /utf-8 /O2 /EHsc /MT src\client.cpp /Fobuild\client.obj /Febuild\tachyscribe-cli.exe /link /OPT:REF
