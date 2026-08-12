@echo off
title 一键提交
powershell -NoProfile -ExecutionPolicy Bypass -File "D:\code\工作\总控台\scripts\ezcommit.ps1" -Path "%~dp0"
pause
