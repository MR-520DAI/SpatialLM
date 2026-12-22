param([string]$PclRoot = 'D:\c_project\mes3d\mes3d\3rd\PCL_1_14_1')

$ErrorActionPreference = 'Stop'
$PclRoot = (Resolve-Path -LiteralPath $PclRoot).Path

function Get-VerifiedArchive($url, $path, $hash) {
    if (!(Test-Path $path)) {
        & curl.exe -fsSL --retry 2 $url -o $path
        if ($LASTEXITCODE) { throw "Download failed: $url" }
    }
    if ((Get-FileHash $path).Hash -ne $hash) { throw "Invalid archive: $path" }
}

function Invoke-ProjectCMake {
    & cmake.exe @args
    if ($LASTEXITCODE) { throw "CMake failed: $args" }
}

function Copy-PclRuntime {
    $vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
    $dump = & $vswhere -latest -products '*' -find 'VC\Tools\MSVC\**\bin\Hostx64\x64\dumpbin.exe' | Select-Object -First 1
    if (!$dump) { throw 'Install the Visual Studio C++ tools.' }
    $folders = @('bin','3rdParty\VTK\bin','3rdParty\Boost\lib','3rdParty\FLANN\bin','..\OpenNI2\Redist')
    $queue = [Collections.Generic.Queue[string]]::new()
    $queue.Enqueue('bin\SpatialLM.exe')
    $seen = @{}
    while ($queue.Count) {
        $imports = & $dump /dependents $queue.Dequeue()
        if ($LASTEXITCODE) { throw 'Cannot inspect DLL dependencies' }
        foreach ($line in $imports) {
            if ($line -notmatch '^\s+([^\s]+\.dll)\s*$') { continue }
            $name = $Matches[1]
            # Use the installed Visual C++ redistributable, including its OpenMP runtime.
            if ($name -match '^(msvcp|vcruntime|vcomp)[0-9]') { continue }
            if ($seen[$name]) { continue }
            $seen[$name] = $true
            foreach ($folder in $folders) {
                $file = Join-Path $PclRoot "$folder\$name"
                if (Test-Path -LiteralPath $file) {
                    Copy-Item -LiteralPath $file -Destination bin -Force
                    $queue.Enqueue("bin\$name")
                    break
                }
            }
        }
    }
}

Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Force deps/ort,deps/llama | Out-Null
    if (!(Test-Path deps/ort/runtimes/win-x64/native/onnxruntime.dll)) {
        Get-VerifiedArchive 'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/microsoft.ml.onnxruntime.1.22.0.nupkg' 'deps/ort.zip' 'D571E63A2329BAACB713F441E65AD75284DE354DB6E1AC435FE4BEBBB417986A'
        & tar.exe -xf deps/ort.zip -C deps/ort build/native/include runtimes/win-x64/native
        if ($LASTEXITCODE) { throw 'Cannot extract ONNX Runtime' }
    }
    if (!(Test-Path deps/llama/CMakeLists.txt)) {
        # The pinned source archive contains the complete llama.cpp tree.
        $release = Invoke-RestMethod 'https://pypi.org/pypi/llama-cpp-python/0.3.16/json'
        $src = $release.urls | Where-Object packagetype -eq 'sdist'
        Get-VerifiedArchive $src.url 'deps/llama.tar.gz' '34ED0F9BD9431AF045BB63D9324AE620AD0536653740E9BB163A2E1FCB973BE6'
        & tar.exe -xf deps/llama.tar.gz -C deps/llama --strip-components=3 llama_cpp_python-0.3.16/vendor/llama.cpp
        if ($LASTEXITCODE) { throw 'Cannot extract llama.cpp' }
    }

    $generator = @('-G','Visual Studio 17 2022','-A','x64')
    $options = @('-DGGML_NATIVE=OFF','-DGGML_AVX2=ON','-DGGML_CUDA=OFF','-DBUILD_SHARED_LIBS=OFF',
                 '-DLLAMA_BUILD_COMMON=OFF','-DLLAMA_BUILD_TOOLS=OFF','-DLLAMA_BUILD_EXAMPLES=OFF',
                 '-DLLAMA_BUILD_TESTS=OFF','-DLLAMA_CURL=OFF')
    Invoke-ProjectCMake -S deps/llama -B deps/llama-build @generator @options
    Invoke-ProjectCMake --build deps/llama-build --config Release --target llama --parallel 8
    Invoke-ProjectCMake -S . -B build @generator "-DPCL_ROOT=$PclRoot"
    Invoke-ProjectCMake --build build --config Release --parallel 8
    Copy-PclRuntime
    & .\bin\SpatialLM.exe --help
    if ($LASTEXITCODE) { throw "Runtime check failed: $LASTEXITCODE" }
} finally {
    Pop-Location
}
