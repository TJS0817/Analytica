$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = "C:\Users\joshe\AppData\Local\Programs\Python\Python311\python.exe"
$venvPath = Join-Path $projectRoot ".venv"
$venvPython = Join-Path $venvPath "Scripts\python.exe"
$activateScript = Join-Path $venvPath "Scripts\Activate.ps1"
$envExample = Join-Path $projectRoot ".env.example"
$envFile = Join-Path $projectRoot ".env"
$ollamaCommand = Get-Command ollama -ErrorAction SilentlyContinue
$defaultModel = "gemma3:4b"

Write-Host ""
Write-Host "Analytica setup starting..." -ForegroundColor Cyan
Write-Host "Project root: $projectRoot"

if (-not (Test-Path $pythonExe)) {
    throw "Python 3.11 was not found at $pythonExe"
}

if (-not (Test-Path $venvPath)) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    & $pythonExe -m venv $venvPath
} else {
    Write-Host "Virtual environment already exists." -ForegroundColor Green
}

Write-Host "Upgrading pip..." -ForegroundColor Yellow
& $venvPython -m pip install --upgrade pip

Write-Host "Installing requirements..." -ForegroundColor Yellow
& $venvPython -m pip install -r (Join-Path $projectRoot "requirements.txt")

if (-not (Test-Path $envFile)) {
    Copy-Item -LiteralPath $envExample -Destination $envFile
    Write-Host "Created .env from .env.example" -ForegroundColor Green
    Write-Host "Review the Ollama settings in $envFile before running the app." `
        -ForegroundColor Yellow
} else {
    Write-Host ".env already exists." -ForegroundColor Green
}

if ($ollamaCommand) {
    Write-Host "Ollama detected. Pulling the default model..." -ForegroundColor Yellow
    & ollama pull $defaultModel
} else {
    Write-Host "Ollama was not found on PATH." -ForegroundColor Yellow
    Write-Host "Install Ollama from https://ollama.com/download and then run:" `
        -ForegroundColor Yellow
    Write-Host "  ollama pull $defaultModel" -ForegroundColor Cyan
}

Write-Host "Running syntax check..." -ForegroundColor Yellow
& $venvPython -m py_compile `
    (Join-Path $projectRoot "app.py") `
    (Join-Path $projectRoot "analytica_engine.py") `
    (Join-Path $projectRoot "utils.py")

Write-Host "Running unit tests..." -ForegroundColor Yellow
& $venvPython -m unittest discover -s (Join-Path $projectRoot "tests") -p "test_*.py"

Write-Host ""
Write-Host "Setup complete." -ForegroundColor Green
Write-Host "Activate the environment with:" -ForegroundColor Cyan
Write-Host "  $activateScript"
Write-Host "Run the app with:" -ForegroundColor Cyan
Write-Host "  streamlit run app.py"
