// Jenkins pipeline for gps_photo_processor (FastAPI + Uvicorn)
// Builds, tests and deploys the app on a WINDOWS Jenkins agent, serving it on port 2100.
//
// Agent prerequisites (one-time, run as Administrator on the Jenkins machine):
//   - Python 3.12, system-wide (rapidocr-onnxruntime does not support 3.13+):
//       winget install --id Python.Python.3.12 -e --scope machine
//   - Microsoft Visual C++ 2015-2022 Redistributable x64 (needed by onnxruntime / torch):
//       winget install --id Microsoft.VCRedist.2015+.x64 -e
//   - Plugins: Pipeline, Git, JUnit (all part of the suggested plugin set)

pipeline {
    // Must resolve to a Windows agent (set label 'windows' if you use labels).
    // Short custom workspace: the default one under C:/WINDOWS/system32/config/systemprofile/...
    // pushes torch's deepest files past the 260-character Windows path limit and pip fails.
    agent {
        node {
            label ''
            customWorkspace "C:/jws/${env.JOB_NAME}"
        }
    }

    parameters {
        string(name: 'APP_PORT',          defaultValue: '2100',     description: 'Port the app listens on')
        string(name: 'APP_HOST',          defaultValue: '0.0.0.0',  description: '0.0.0.0 = reachable from the network, 127.0.0.1 = this machine only')
        string(name: 'PYTHON_EXE',        defaultValue: 'C:/Program Files/Python312/python.exe', description: 'Python 3.12 interpreter on the Jenkins agent (system-wide install, so the Jenkins service account can use it)')
        string(name: 'DEPLOY_DIR',        defaultValue: 'C:/apps/gps_photo_processor', description: 'Where the running copy of the app lives (outside the Jenkins workspace)')
        string(name: 'EASYOCR_MODEL_DIR', defaultValue: 'C:/ProgramData/EasyOCR', description: 'Shared EasyOCR model folder (~300 MB, downloaded once on first OCR use)')
        booleanParam(name: 'RUN_TESTS',   defaultValue: true,       description: 'Run the pytest suite before deploying (~4 min)')
    }

    options {
        disableConcurrentBuilds()
        timeout(time: 60, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '20'))
    }

    environment {
        // Build parameters are NOT exported as env vars on the first build, so map them explicitly
        APP_PORT                      = "${params.APP_PORT}"
        APP_HOST                      = "${params.APP_HOST}"
        PYTHON_EXE                    = "${params.PYTHON_EXE}"
        DEPLOY_DIR                    = "${params.DEPLOY_DIR}"
        APP_DIR                       = 'gps_photo_processor'
        PYTHONUTF8                    = '1'   // avoids EasyOCR progress-bar UnicodeEncodeError on Windows
        PIP_DISABLE_PIP_VERSION_CHECK = '1'
        EASYOCR_MODULE_PATH           = "${params.EASYOCR_MODEL_DIR}"
    }

    stages {
        stage('Setup Python env') {
            steps {
                powershell '''
                    $ErrorActionPreference = "Stop"
                    # Find Python 3.12: PYTHON_EXE parameter -> system-wide default -> per-user installs -> py launcher
                    $basePy = $null
                    $userInstalls = @(Get-ChildItem -Path "C:/Users/*/AppData/Local/Programs/Python/Python312/python.exe" -ErrorAction SilentlyContinue |
                                      Select-Object -ExpandProperty FullName)
                    foreach ($c in @($env:PYTHON_EXE, "C:/Program Files/Python312/python.exe") + $userInstalls) {
                        if (-not [string]::IsNullOrWhiteSpace($c) -and (Test-Path $c)) { $basePy = $c; break }
                    }
                    if (-not $basePy -and (Get-Command py -ErrorAction SilentlyContinue)) {
                        try {
                            $found = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
                            if ($LASTEXITCODE -eq 0 -and $found) { $basePy = ($found | Select-Object -Last 1).Trim() }
                        } catch { }
                    }
                    if (-not $basePy) {
                        throw ("Python 3.12 not found on this Jenkins machine (tried PYTHON_EXE='$env:PYTHON_EXE', " +
                               "C:/Program Files/Python312/python.exe, C:/Users/*/AppData/Local/Programs/Python/Python312 and 'py -3.12'). Install it as Administrator: " +
                               "winget install --id Python.Python.3.12 -e --scope machine")
                    }
                    & $basePy -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)"
                    if ($LASTEXITCODE -ne 0) { throw "$basePy is not Python 3.12 (rapidocr-onnxruntime needs 3.12)." }
                    Write-Host "Using Python: $basePy"
                    & $basePy --version
                    Set-Location $env:APP_DIR
                    if (-not (Test-Path ".venv/Scripts/python.exe")) {
                        Write-Host "Creating CI virtual environment with $basePy"
                        & $basePy -m venv .venv
                        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                    }
                    & .venv/Scripts/python.exe -m pip install -r requirements.txt
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                    & .venv/Scripts/python.exe -m pip check
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                    & .venv/Scripts/python.exe -c "from rapidocr_onnxruntime import RapidOCR; RapidOCR(); print('RapidOCR OK')"
                    if ($LASTEXITCODE -ne 0) { Write-Host "RapidOCR failed to load - is the VC++ Redistributable installed on this agent?"; exit $LASTEXITCODE }
                '''
            }
        }

        stage('Test') {
            when { expression { params.RUN_TESTS } }
            steps {
                powershell '''
                    Set-Location $env:APP_DIR
                    & .venv/Scripts/python.exe -m pytest -v -p no:cacheprovider --junitxml=test-results.xml
                    exit $LASTEXITCODE
                '''
            }
            post {
                always {
                    junit allowEmptyResults: true, testResults: 'gps_photo_processor/test-results.xml'
                }
            }
        }

        stage('Deploy') {
            environment {
                // Keep the server alive after the build finishes (Jenkins kills spawned processes otherwise)
                JENKINS_NODE_COOKIE = 'dontKillMe'
                BUILD_ID            = 'dontKillMe'
            }
            steps {
                powershell '''
                    $ErrorActionPreference = "Stop"
                    $port   = [int]$env:APP_PORT
                    $deploy = $env:DEPLOY_DIR
                    $src    = Join-Path $env:WORKSPACE $env:APP_DIR

                    # 1. Stop the previous instance (only if it is our Python/Uvicorn process)
                    $owners = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
                              Select-Object -ExpandProperty OwningProcess -Unique
                    foreach ($procId in $owners) {
                        $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
                        if ($null -eq $p) { continue }
                        if ($p.ProcessName -notlike "python*") {
                            throw "Port $port is used by '$($p.ProcessName)' (PID $procId), not by this app. Free the port or change APP_PORT."
                        }
                        Write-Host "Stopping previous instance PID $procId on port $port"
                        Stop-Process -Id $procId -Force
                    }
                    Start-Sleep -Seconds 2

                    # 2. Copy the application code (data/venv/logs in DEPLOY_DIR are kept)
                    New-Item -ItemType Directory -Force -Path $deploy, "$deploy/logs" | Out-Null
                    foreach ($dir in @("app", "static")) {
                        robocopy "$src/$dir" "$deploy/$dir" /MIR /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
                        if ($LASTEXITCODE -ge 8) { throw "robocopy of $dir failed with code $LASTEXITCODE" }
                    }
                    Copy-Item "$src/requirements.txt" "$deploy/requirements.txt" -Force

                    # 3. Runtime virtual environment
                    $py = "$deploy/.venv/Scripts/python.exe"
                    if (-not (Test-Path $py)) {
                        # Same Python 3.12 that the Setup stage found (base interpreter of the CI venv)
                        $basePy = (& "$src/.venv/Scripts/python.exe" -c "import sys; print(sys._base_executable)").Trim()
                        Write-Host "Creating runtime virtual environment with $basePy"
                        & $basePy -m venv "$deploy/.venv"
                        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                    }
                    & $py -m pip install -r "$deploy/requirements.txt"
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

                    # 4. Start Uvicorn in the background
                    $outLog = "$deploy/logs/uvicorn.out.log"
                    $errLog = "$deploy/logs/uvicorn.err.log"
                    $uvArgs = @("-m", "uvicorn", "app.main:app", "--host", $env:APP_HOST, "--port", "$port")
                    $proc = Start-Process -FilePath $py -ArgumentList $uvArgs -WorkingDirectory $deploy `
                                          -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru
                    Set-Content -Path "$deploy/app.pid" -Value $proc.Id -Encoding ascii
                    Write-Host "Started Uvicorn PID $($proc.Id)"

                    # 5. Health check
                    $url = "http://127.0.0.1:$port/api/health"
                    for ($i = 0; $i -lt 90; $i++) {
                        if ($proc.HasExited) { Get-Content $errLog -Tail 40; throw "Uvicorn exited with code $($proc.ExitCode)" }
                        try {
                            $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2
                            if ($r.StatusCode -eq 200) { Write-Host "Health check OK: $($r.Content)"; exit 0 }
                        } catch { }
                        Start-Sleep -Seconds 1
                    }
                    Get-Content $errLog -Tail 40
                    throw "Health check failed: $url did not respond within 90 s"
                '''
            }
        }
    }

    post {
        success {
            echo "Deployed: http://<this-machine>:${params.APP_PORT}  (health: /api/health)"
        }
        failure {
            echo "Build failed - check the stage log above and ${params.DEPLOY_DIR}/logs/uvicorn.err.log"
        }
    }
}
