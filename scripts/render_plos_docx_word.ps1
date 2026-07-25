[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Config,
    [switch]$ForceOverwrite
)

$ErrorActionPreference = "Stop"

function Get-Sha256 {
    param([Parameter(Mandatory = $true)][string]$LiteralPath)
    return (Get-FileHash -LiteralPath $LiteralPath -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Resolve-ProjectPath {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [Parameter(Mandatory = $true)][string]$RelativePath
    )
    return [System.IO.Path]::GetFullPath((Join-Path $ProjectRoot $RelativePath))
}

function Get-ProjectRelativePath {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [Parameter(Mandatory = $true)][string]$TargetPath
    )
    $baseWithSeparator = $ProjectRoot.TrimEnd("\", "/") + [System.IO.Path]::DirectorySeparatorChar
    $baseUri = New-Object System.Uri($baseWithSeparator)
    $targetUri = New-Object System.Uri([System.IO.Path]::GetFullPath($TargetPath))
    return [System.Uri]::UnescapeDataString(
        $baseUri.MakeRelativeUri($targetUri).ToString()
    )
}

$configFile = (Resolve-Path -LiteralPath $Config).Path
$settings = Get-Content -LiteralPath $configFile -Raw -Encoding UTF8 | ConvertFrom-Json
if ($settings.schema_version -ne 1) {
    throw "Unsupported build configuration schema_version=$($settings.schema_version); expected 1."
}

$configDirectory = Split-Path -Parent $configFile
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $configDirectory $settings.project_root))
$submissionDirectory = Resolve-ProjectPath -ProjectRoot $projectRoot -RelativePath $settings.paths.submission_dir
$renderDirectory = Resolve-ProjectPath -ProjectRoot $projectRoot -RelativePath $settings.word_render.render_dir
$auditFile = Resolve-ProjectPath -ProjectRoot $projectRoot -RelativePath $settings.word_render.audit_file
$pngDpi = [int]$settings.word_render.png_dpi

if (-not (Test-Path -LiteralPath $submissionDirectory -PathType Container)) {
    throw "Configured submission directory does not exist: $submissionDirectory"
}
if (Test-Path -LiteralPath $renderDirectory) {
    if (-not $ForceOverwrite) {
        throw "Configured Word render directory already exists; refusing to overwrite: $renderDirectory"
    }
    $qaRoot = [System.IO.Path]::GetFullPath((Join-Path $projectRoot "qa"))
    $renderFull = [System.IO.Path]::GetFullPath($renderDirectory)
    if (-not $renderFull.StartsWith($qaRoot + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to replace a render directory outside the project QA directory: $renderFull"
    }
    Remove-Item -LiteralPath $renderFull -Recurse -Force
}
if (Test-Path -LiteralPath $auditFile) {
    if (-not $ForceOverwrite) {
        throw "Configured Word render audit already exists; refusing to overwrite: $auditFile"
    }
    $qaRoot = [System.IO.Path]::GetFullPath((Join-Path $projectRoot "qa"))
    $auditFull = [System.IO.Path]::GetFullPath($auditFile)
    if (-not $auditFull.StartsWith($qaRoot + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to replace a render audit outside the project QA directory: $auditFull"
    }
    Remove-Item -LiteralPath $auditFull -Force
}

$pdftoppm = Get-Command pdftoppm.exe -ErrorAction SilentlyContinue
if ($null -eq $pdftoppm) {
    $pdftoppm = Get-Command pdftoppm -ErrorAction SilentlyContinue
}
if ($null -eq $pdftoppm) {
    throw "pdftoppm is required to produce page-level PNGs for visual QA."
}

New-Item -ItemType Directory -Path $renderDirectory | Out-Null
New-Item -ItemType Directory -Path (Split-Path -Parent $auditFile) -Force | Out-Null

$documents = @()
$wordVersion = $null
$wordBuild = $null
foreach ($fileName in $settings.docx.generated_files) {
    $docxPath = Join-Path $submissionDirectory ([string]$fileName)
    if (-not (Test-Path -LiteralPath $docxPath -PathType Leaf)) {
        throw "Configured DOCX is missing: $docxPath"
    }
    $stem = [System.IO.Path]::GetFileNameWithoutExtension($docxPath)
    $pdfPath = Join-Path $renderDirectory ($stem + ".pdf")
    $pageDirectory = Join-Path $renderDirectory ($stem + "_pages")
    New-Item -ItemType Directory -Path $pageDirectory | Out-Null

    # A fresh native Word process per document avoids one damaged document
    # invalidating the COM server for every later render.
    $word = $null
    $document = $null
    try {
        $word = New-Object -ComObject Word.Application
        $word.Visible = $false
        $word.DisplayAlerts = 0
        if ($null -eq $wordVersion) {
            $wordVersion = [string]$word.Version
            $wordBuild = [string]$word.Build
        }
        $document = $word.Documents.Open($docxPath, $false, $true)
        $pageCount = [int]$document.ComputeStatistics(2)
        $document.ExportAsFixedFormat($pdfPath, 17)
    }
    finally {
        if ($null -ne $document) {
            try {
                $document.Close(0)
            }
            catch {
                # The export can complete even if Word exits before Close.
            }
            [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($document)
        }
        if ($null -ne $word) {
            try {
                $word.Quit()
            }
            catch {
                # A completed export remains valid if the COM server has exited.
            }
            [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word)
        }
        [GC]::Collect()
        [GC]::WaitForPendingFinalizers()
    }

    if (-not (Test-Path -LiteralPath $pdfPath -PathType Leaf)) {
        throw "Microsoft Word did not produce the expected PDF: $pdfPath"
    }

    $pagePrefix = Join-Path $pageDirectory "page"
    & $pdftoppm.Source -png -r $pngDpi $pdfPath $pagePrefix
    if ($LASTEXITCODE -ne 0) {
        throw "pdftoppm failed for $pdfPath with exit code $LASTEXITCODE"
    }
    $pagePngs = @(
        Get-ChildItem -LiteralPath $pageDirectory -Filter "page-*.png" -File |
            Sort-Object Name
    )
    if ($pagePngs.Count -ne $pageCount) {
        throw "Rendered PNG page count mismatch for ${fileName}: Word=$pageCount PNG=$($pagePngs.Count)"
    }

    $documents += [ordered]@{
        file = [string]$fileName
        docx_bytes = (Get-Item -LiteralPath $docxPath).Length
        docx_sha256 = Get-Sha256 -LiteralPath $docxPath
        pdf = Get-ProjectRelativePath -ProjectRoot $projectRoot -TargetPath $pdfPath
        pdf_bytes = (Get-Item -LiteralPath $pdfPath).Length
        pdf_sha256 = Get-Sha256 -LiteralPath $pdfPath
        page_count = $pageCount
        png_page_count = $pagePngs.Count
        png_dpi = $pngDpi
        page_png_sha256 = [ordered]@{}
    }
    foreach ($page in $pagePngs) {
        $documents[-1].page_png_sha256[$page.Name] = Get-Sha256 -LiteralPath $page.FullName
    }
}

$audit = [ordered]@{
    status = "TECHNICAL_PASS"
    build_id = [string]$settings.build_id
    generated_at_utc = [DateTime]::UtcNow.ToString("o")
    renderer = "Microsoft Word native ExportAsFixedFormat"
    microsoft_word_version = $wordVersion
    microsoft_word_build = $wordBuild
    config_file = Get-ProjectRelativePath -ProjectRoot $projectRoot -TargetPath $configFile
    config_sha256 = Get-Sha256 -LiteralPath $configFile
    submission_directory = Get-ProjectRelativePath -ProjectRoot $projectRoot -TargetPath $submissionDirectory
    render_directory = Get-ProjectRelativePath -ProjectRoot $projectRoot -TargetPath $renderDirectory
    documents = $documents
    manual_visual_review = [ordered]@{
        status = "PENDING"
        required = [bool]$settings.word_render.require_visual_pass
        review_file = [string]$settings.word_render.visual_review_file
    }
}

$auditJson = $audit | ConvertTo-Json -Depth 12
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($auditFile, $auditJson, $utf8NoBom)
$audit | ConvertTo-Json -Depth 12
