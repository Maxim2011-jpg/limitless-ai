@echo off
title Limitless AI - Code-KI installieren
echo Laedt die Code-KI qwen2.5-coder:14b (ca. 9 GB) in Ollama ...
echo.
ollama pull qwen2.5-coder:14b
echo.
if errorlevel 1 (echo [!] Hat nicht geklappt - laeuft Ollama?) else (echo Fertig! Seite neu laden - dann gibt es den Knopf "Code".)
pause
