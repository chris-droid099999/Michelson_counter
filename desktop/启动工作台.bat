@echo off
chcp 65001 >nul
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.9 或更高版本，并勾选 "Add Python to PATH"。
    echo 首次使用请运行：pip install -r requirements.txt
    pause
    exit /b 1
)
echo 正在启动迈克尔逊干涉计数工作台...
echo 启动就绪后浏览器将自动打开 http://127.0.0.1:8765/
echo 关闭此窗口即可停止服务。
echo.
python app\server.py --port 8765 --open-browser
if errorlevel 1 pause
