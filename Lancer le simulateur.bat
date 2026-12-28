@echo off
title Simulateur de resiliation
cd /d "%~dp0"
set "ENVT=%USERPROFILE%\.venvs\resiliation"
set "PYTHON=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
if exist "%ENVT%\pret.txt" goto lancer
echo Premiere utilisation : installation des bibliotheques, quelques minutes...
"%PYTHON%" -m venv "%ENVT%" || goto erreur
"%ENVT%\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt || goto erreur
echo ok> "%ENVT%\pret.txt"
:lancer
echo Le simulateur s'ouvre dans votre navigateur : http://localhost:8502
echo Gardez cette fenetre ouverte. Fermez-la pour arreter le simulateur.
"%ENVT%\Scripts\python.exe" -m streamlit run app\streamlit_app.py --server.port 8502 --server.headless false --browser.gatherUsageStats false
pause
exit /b
:erreur
echo L'installation a echoue. Verifiez que Python 3.12 est installe et que vous avez Internet.
pause
