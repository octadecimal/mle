@echo off
if "%1"=="" (
    echo Usage: mle ^<command^> [options]
    echo Commands: eval, rollout, feature
    exit /b 1
)

set COMMAND=%1
set ARGS=
:loop
shift
if "%1"=="" goto :done
set ARGS=%ARGS% %1
goto :loop
:done

if "%COMMAND%"=="eval" (
    uv run mle-eval %ARGS%
) else if "%COMMAND%"=="rollout" (
    uv run mle-rollout %ARGS%
) else if "%COMMAND%"=="feature" (
    uv run mle-feature %ARGS%
) else (
    echo Unknown command: %COMMAND%
    echo Available commands: eval, rollout, feature
    exit /b 1
)
