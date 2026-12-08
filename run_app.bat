@echo off
rem KUVIS: start the map app (creates the environment and runs the data mining on first use).
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python environment .venv ...
    py -3.12 -m venv .venv || python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
if not exist "results\summary.json" (
    echo Running the data-mining steps ...
    ".venv\Scripts\python.exe" data_mining\run_all.py
)
echo Opening http://localhost:8501  (close this window to stop the app)
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py --server.port 8501 --server.headless false
