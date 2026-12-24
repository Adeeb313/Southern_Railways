@echo off
cd /d "%~dp0"
if "%~1"=="" (
  echo Usage: run_pipeline.bat "path\to\video.mp4"
  pause
  exit /b 1
)
python -m pipeline.run_pipeline --input "%~1"
pause
