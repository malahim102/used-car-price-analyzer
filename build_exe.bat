@echo off
rem Builds CarPriceAnalyzer.exe (double-click this file on Windows)
cd /d "%~dp0"
if not exist used_cars_pakistan.csv (
    echo used_cars_pakistan.csv is missing. Put it in this folder first.
    pause
    exit /b 1
)
python -m pip install pandas numpy scipy matplotlib pyinstaller
if errorlevel 1 goto failed
python -m PyInstaller --noconfirm --clean --onefile --windowed --name CarPriceAnalyzer --add-data "used_cars_pakistan.csv;." car_price_gui.py
if errorlevel 1 goto failed
echo.
echo DONE. Your file is: dist\CarPriceAnalyzer.exe
pause
exit /b 0
:failed
echo.
echo Build FAILED. Take a screenshot of the error above.
pause
exit /b 1
