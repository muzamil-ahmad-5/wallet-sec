@echo off
cd /d "%~dp0"
"C:\Users\Muzamil\AppData\Local\Python\bin\python.exe" -m streamlit run app.py --server.port=8501
pause
