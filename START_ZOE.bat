@echo off
title Z.O.E - Multimodal AI Companion (Student API Capstone Edition)
color 0B
cd /d "%~dp0"

echo ======================================================================
echo           Z.O.E MULTIMODAL AI COMPANION (100%% ON-DEVICE)
echo ======================================================================
echo   Engine:        Continuous Wilsonian Neural RG Braid Dense Apex
echo   Context:       4,096 Tokens (YaRN RoPE)
echo   Hardware:      cuBLAS Tensor Cores + FAISS Semantic Vector Memory
echo   Student Mode:  Modular API Skills Engine (skills/)
echo   Web Interface: http://localhost:5001/
echo ======================================================================
echo.

:: Detect Python environment
set PYTHON=""
if exist "%~dp0.venv\Scripts\python.exe" (
    set PYTHON="%~dp0.venv\Scripts\python.exe"
) else if exist "D:\Antigravity\Polymath\.venv\Scripts\python.exe" (
    set PYTHON="D:\Antigravity\Polymath\.venv\Scripts\python.exe"
) else (
    set PYTHON="python"
)

echo [INFO] Using Python: %PYTHON%

echo [1/2] Opening Z.O.E Web Interface...
start "Z.O.E Browser" cmd /c "timeout /t 3 >nul & start http://localhost:5001/"

echo [2/2] Starting Z.O.E Multimodal Server...
%PYTHON% zoe_server.py

pause
