<#
PromptShield — Step 19: verify a clean installation in a SEPARATE sibling directory.

Run from the original project root:
  powershell -NoProfile -ExecutionPolicy Bypass -File .\verify_clean_install.ps1

This script NEVER runs model-training or Test-evaluation scripts. It copies the
existing frozen evidence, creates a NEW virtual environment, installs exactly
what requirements.lock.txt specifies, checks config + frozen predictions,
runs the complete pytest suite and four Streamlit page smoke tests, and verifies protected-file hashes.

Requires Windows, PowerShell, network/PyPI access for dependency installation,
and a working Python 3.13 environment or Python launcher.
#>
[CmdletBinding()]
param(
    [string]$Destination = "",
    [switch]$SkipDashboardSmoke
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Assert-LastExit([string]$Name) {
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE. The original project was not modified."
    }
}

function Hash-Of([string]$Root, [string]$Relative) {
    $file = Join-Path $Root $Relative
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Missing required evidence: $file"
    }
    return (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
}

$source = [System.IO.Path]::GetFullPath($PSScriptRoot).TrimEnd('\', '/')
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
if ([string]::IsNullOrWhiteSpace($Destination)) {
    $Destination = Join-Path (Split-Path -Path $source -Parent) "PromptShield_clean_verify_$stamp"
}
$Destination = [System.IO.Path]::GetFullPath($Destination).TrimEnd('\', '/')

if ($Destination.Equals($source, [System.StringComparison]::OrdinalIgnoreCase) -or
    $Destination.StartsWith($source + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Destination must be OUTSIDE the original project folder."
}
if (Test-Path -LiteralPath $Destination) {
    throw "Destination already exists; choose a NEW empty path: $Destination"
}

$required = @(
    'app.py', 'build_config.py', 'verify_project_integrity.py',
    'test_integrity_helpers.py', 'test_assignment_fixture.py',
    'test_data_boundaries.py', 'test_portable_paths.py',
    'test_data_overview_filters.py', 'test_data_overview_rendering.py',
    'portable_paths.py', 'data_overview_filters.py', 'smoke_dashboard.py',
    'requirements.lock.txt', 'config.json', 'selection_manifest.json',
    'validation_results.csv', 'metrics.csv', 'predictions.csv', 'data_audit.csv',
    'analyze_prompt_page.py', 'compare_models_page.py', 'compare_models_core.py',
    'inspect_behaviour_page.py', 'inspect_behaviour_core.py',
    'data\cleaned_dataset\dataset_dict.json',
    'outputs\audit\split_manifest.csv',
    'outputs\models\baseline_validation.json'
)
foreach ($rel in $required) {
    if (-not (Test-Path -LiteralPath (Join-Path $source $rel))) {
        throw "Required file is missing in the original project: $rel"
    }
}

$modelDir = Join-Path $source 'artifacts\models'
if (-not (Test-Path -LiteralPath $modelDir -PathType Container)) {
    throw "Missing artifacts/models directory"
}
$modelFiles = @(Get-ChildItem -LiteralPath $modelDir -Filter '*.joblib' -File)
if ($modelFiles.Count -lt 4) {
    throw "Expected at least 4 saved learned model pipelines; found $($modelFiles.Count)."
}
$protected = @(
    'config.json', 'selection_manifest.json', 'validation_results.csv',
    'metrics.csv', 'predictions.csv', 'data_audit.csv', 'requirements.lock.txt'
)
foreach ($f in $modelFiles) {
    $protected += (Join-Path 'artifacts\models' $f.Name)
}
$originalHashes = @{}
foreach ($rel in $protected) {
    $originalHashes[$rel] = Hash-Of $source $rel
}

Write-Host "=== PROMPTSHIELD CLEAN INSTALL CHECK ==="
Write-Host "Original: $source"
Write-Host "Clean copy: $Destination"
Write-Host "Copying project, excluding virtualenv, Git metadata, caches and common secrets..."

New-Item -ItemType Directory -Path $Destination | Out-Null
$robocopyArgs = @(
    $source, $Destination, '/E', '/R:1', '/W:1', '/NP',
    '/NFL', '/NDL', '/NJH', '/NJS',
    '/XD', '.venv', '.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache', 'node_modules',
    '/XF', '.env', '.env.local', 'secrets.toml', '*.pem', '*.key', '*.pfx'
)
& robocopy.exe @robocopyArgs | Out-Null
$copyResult = $LASTEXITCODE
# Robocopy uses 0..7 for success/partial differences; >=8 means error.
if ($copyResult -ge 8) {
    throw "Robocopy failed with exit code $copyResult. Original project untouched."
}

foreach ($rel in $protected) {
    if ((Hash-Of $Destination $rel) -ne $originalHashes[$rel]) {
        throw "The clean copy differs from original evidence: $rel"
    }
}
Write-Host "[PASS] Protected artifacts copied without alteration."

$venvRoot = Join-Path $Destination '.venv'
$sourcePython = Join-Path $source '.venv\Scripts\python.exe'
Write-Host "Creating a NEW Python virtual environment..."
if (Test-Path -LiteralPath $sourcePython -PathType Leaf) {
    & $sourcePython -m venv $venvRoot
    Assert-LastExit 'Creating clean venv with original Python'
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.13 -m venv $venvRoot
    Assert-LastExit 'Creating clean venv with py -3.13'
} else {
    throw "No Python 3.13 interpreter found. Install Python 3.13 and rerun in a NEW destination."
}

$python = Join-Path $venvRoot 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "New virtual environment has no python.exe: $python"
}
Push-Location -LiteralPath $Destination
try {
    & $python -c 'import sys, pathlib; p=pathlib.Path(sys.argv[1]).resolve(); print(sys.version.split()[0]); assert sys.version_info[:2] == (3,13); assert pathlib.Path(sys.prefix).resolve() == p; assert sys.prefix != sys.base_prefix' $venvRoot
    Assert-LastExit 'Confirming independent Python 3.13 virtualenv'

    Write-Host "Installing exact dependencies from requirements.lock.txt..."
    & $python -m pip install -r requirements.lock.txt
    Assert-LastExit 'pip install from lock file'

    & $python -m pip check
    Assert-LastExit 'pip dependency consistency check'

    Write-Host "Checking the frozen config against the clean environment..."
    & $python build_config.py --check
    Assert-LastExit 'build_config.py --check'

    Write-Host "Running the COMPLETE project pytest suite in the clean copy..."
    & $python -m pytest -q
    Assert-LastExit 'pytest'

    Write-Host "Verifying frozen files, Train-only TF-IDF and replaying 12 saved predictions..."
    & $python verify_project_integrity.py --no-report
    Assert-LastExit 'verify_project_integrity.py --no-report'

    if (-not $SkipDashboardSmoke) {
        Write-Host "Smoke-testing all four Streamlit pages without a browser..."
        & $python smoke_dashboard.py
        Assert-LastExit 'smoke_dashboard.py'
    }

    foreach ($rel in $protected) {
        if ((Hash-Of $Destination $rel) -ne $originalHashes[$rel]) {
            throw "A protected file in the CLEAN COPY changed during testing: $rel"
        }
        if ((Hash-Of $source $rel) -ne $originalHashes[$rel]) {
            throw "A protected ORIGINAL project file changed unexpectedly: $rel"
        }
    }
    Write-Host "[PASS] Protected hashes unchanged in source and clean copy."
    Write-Host "=== STEP 19 CLEAN INSTALL STATUS: PASS ==="
    Write-Host "Clean project path: $Destination"
    Write-Host "To open the UI from the clean copy, run:"
    Write-Host "cd `"$Destination`""
    Write-Host '.\.venv\Scripts\python.exe -m streamlit run app.py'
} finally {
    Pop-Location
}
