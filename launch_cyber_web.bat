@echo off
cd /d "%~dp0"
start "" http://127.0.0.1:8000
"C:\Users\Muzamil\AppData\Local\Python\bin\python.exe" -m uvicorn web_server:app --host 127.0.0.1 --port 8000
pause
