@echo off

REM Activate the virtual environment
call my_env\Scripts\activate

REM Change to src directory
cd src

REM Run FastAPI application correctly
uvicorn "app.app:create_app" --factory --reload --host 127.0.0.1 --port 8000

pause
x