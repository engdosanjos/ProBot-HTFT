@echo off
echo 🚀 Iniciando Goal Prediction System...

REM Verifica se é a primeira execução
if not exist "config.json" (
    echo 📋 Primeira execução detectada. Executando setup...
    py setup.py
    
    if errorlevel 1 (
        echo ❌ Setup falhou. Verifique os erros acima.
        pause
        exit /b 1
    )
)

REM Cria diretório de logs
if not exist "logs" mkdir logs

REM Inicia servidor web
echo 🌐 Iniciando servidor web...
start /b py web_server.py

REM Aguarda servidor inicializar
timeout /t 3 /nobreak > nul

REM Inicia sistema principal
echo 🎯 Iniciando sistema principal...
py main_orchestrator.py

pause