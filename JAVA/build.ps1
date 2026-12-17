param(
    [ValidateSet('all', 'day01-helloworld', 'day02-basic', 'day03-class', 'day04-API', 'stone-maze')]
    [string]$Module = 'all',
    [ValidatePattern('^([A-Za-z_$][A-Za-z0-9_$]*\.)*[A-Za-z_$][A-Za-z0-9_$]*$')]
    [string]$MainClass,
    [switch]$Smoke
)

$ErrorActionPreference = 'Stop'
Get-Command javac -ErrorAction Stop | Out-Null
Get-Command java -ErrorAction Stop | Out-Null
if ($MainClass -and $Module -eq 'all') {
    throw 'Choose one -Module when using -MainClass.'
}

$modules = @('day01-helloworld', 'day02-basic', 'day03-class', 'day04-API', 'stone-maze')
if ($Module -ne 'all') { $modules = @($Module) }

Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($moduleName in $modules) {
        $sourceRoot = Join-Path $PSScriptRoot "$moduleName/src"
        $classes = Join-Path $PSScriptRoot "$moduleName/build/classes"
        $sources = @(Get-ChildItem -LiteralPath $sourceRoot -Recurse -File -Filter '*.java' |
            Sort-Object FullName | ForEach-Object { $_.FullName })
        if ($sources.Count -eq 0) { throw "No sources in $moduleName" }
        New-Item -ItemType Directory -Path $classes -Force | Out-Null
        & javac -encoding UTF-8 --release 17 -proc:none -d $classes @sources
        if ($LASTEXITCODE -ne 0) { throw "Compilation failed: $moduleName" }
        Write-Output "COMPILED $moduleName ($($sources.Count) source files)"
    }

    if ($Smoke) {
        $examples = @(
            @('day01-helloworld', 'DataType.HelloWorld'),
            @('day01-helloworld', 'DataType.LiteralDemo'),
            @('day02-basic', 'Type.TypeDemo'),
            @('day02-basic', 'IfSwitch.ifswitch'),
            @('day02-basic', 'method.MethodDemo'),
            @('day03-class', 'enumdemo.Test'),
            @('day03-class', 'innerclassdemo.Test'),
            @('day03-class', 'interfacedemo.Test'),
            @('day03-class', 'singleinstance.Test'),
            @('day03-class', 'lambdademo.lambda'),
            @('day04-API', 'arraylist.ArrayListDemo')
        )
        foreach ($example in $examples) {
            if ($Module -ne 'all' -and $example[0] -ne $Module) { continue }
            $classes = Join-Path $PSScriptRoot "$($example[0])/build/classes"
            & java '-Dfile.encoding=UTF-8' '-Djava.awt.headless=true' -cp $classes $example[1]
            if ($LASTEXITCODE -ne 0) { throw "Example failed: $($example[1])" }
            Write-Output "PASS $($example[1])"
        }
        $imageRoot = Join-Path $PSScriptRoot 'stone-maze/src/image'
        foreach ($name in @((0..15 | ForEach-Object { "$_.png" })) + @('background.png', 'win.png')) {
            if (!(Test-Path -LiteralPath (Join-Path $imageRoot $name) -PathType Leaf)) {
                throw "Missing game resource: $name"
            }
        }
        Write-Output 'PASS stone-maze resources (18 PNG files)'
    }

    if ($MainClass) {
        $classes = Join-Path $PSScriptRoot "$Module/build/classes"
        & java '-Dfile.encoding=UTF-8' -cp $classes $MainClass
        if ($LASTEXITCODE -ne 0) { throw "Application failed: $MainClass" }
    }
}
finally { Pop-Location }
