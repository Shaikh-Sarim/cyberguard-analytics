$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Test-Path ".venv312\Scripts\python.exe") {
    & ".venv312\Scripts\python.exe" -m streamlit run app.py
} elseif (Test-Path ".venv\Scripts\python.exe") {
    & ".venv\Scripts\python.exe" -m streamlit run app.py
} else {
    py -3.12 -m streamlit run app.py
}
