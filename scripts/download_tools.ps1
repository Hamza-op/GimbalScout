param(
    [string]$Destination = "$PSScriptRoot\..\assets",
    [string]$FfmpegUrl = "",
    [string]$YoloUrl = $env:YOLO_ONNX_URL
)

$ErrorActionPreference = "Stop"

$Destination = [System.IO.Path]::GetFullPath($Destination)
$tmpRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("video-tool-assets-" + [System.Guid]::NewGuid().ToString("N"))

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
New-Item -ItemType Directory -Force -Path $tmpRoot | Out-Null

function Download-WithMirrors {
    param(
        [string[]]$Urls,
        [string]$OutFile
    )
    foreach ($url in $Urls) {
        if (-not $url) { continue }
        Write-Host "Downloading from $url"
        if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
            & curl.exe --fail --show-error --location --connect-timeout 20 --max-time 600 --retry 5 --retry-delay 5 --retry-all-errors $url -o $OutFile
            if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile) -and (Get-Item $OutFile).Length -gt 1024) {
                return
            }
            Write-Warning "curl failed for $url (exit $LASTEXITCODE); trying next mirror..."
        } else {
            try {
                Invoke-WebRequest -Uri $url -OutFile $OutFile -UseBasicParsing -TimeoutSec 300
                if ((Test-Path $OutFile) -and (Get-Item $OutFile).Length -gt 1024) {
                    return
                }
            } catch {
                Write-Warning "Invoke-WebRequest failed for $url ($($_.Exception.Message)); trying next mirror..."
            }
        }
        Remove-Item -LiteralPath $OutFile -Force -ErrorAction SilentlyContinue
    }
    throw "Unable to download archive from any configured mirror."
}

try {
    $ffmpegArchive = Join-Path $Destination "ffmpeg-tools.zip"

    if (Test-Path $ffmpegArchive) {
        Write-Host "ffmpeg tools archive already exists in $Destination"
    } else {
        $archive = Join-Path $tmpRoot "ffmpeg.zip"
        $extractDir = Join-Path $tmpRoot "ffmpeg"
        $toolDir = Join-Path $tmpRoot "ffmpeg-tools"

        $mirrors = @()
        if ($FfmpegUrl) { $mirrors += $FfmpegUrl }
        $mirrors += @(
            "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip",
            "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
        )

        Download-WithMirrors -Urls $mirrors -OutFile $archive

        Write-Host "Extracting ffmpeg tools"
        Expand-Archive -Path $archive -DestinationPath $extractDir -Force

        $downloadedFfmpeg = Get-ChildItem -Path $extractDir -Recurse -Filter "ffmpeg.exe" | Select-Object -First 1
        $downloadedFfprobe = Get-ChildItem -Path $extractDir -Recurse -Filter "ffprobe.exe" | Select-Object -First 1

        if ($null -eq $downloadedFfmpeg -or $null -eq $downloadedFfprobe) {
            throw "Downloaded ffmpeg archive did not contain ffmpeg.exe and ffprobe.exe"
        }

        New-Item -ItemType Directory -Force -Path $toolDir | Out-Null
        Copy-Item -LiteralPath $downloadedFfmpeg.FullName -Destination (Join-Path $toolDir "ffmpeg.exe") -Force
        Copy-Item -LiteralPath $downloadedFfprobe.FullName -Destination (Join-Path $toolDir "ffprobe.exe") -Force

        Write-Host "Compressing ffmpeg tools archive"
        Compress-Archive -LiteralPath (Join-Path $toolDir "ffmpeg.exe"), (Join-Path $toolDir "ffprobe.exe") -DestinationPath $ffmpegArchive -CompressionLevel Optimal -Force
    }

    if ($YoloUrl) {
        $yolo = Join-Path $Destination "yolo.onnx"
        if (Test-Path $yolo) {
            Write-Host "YOLO model already exists in $Destination"
        } else {
            Download-WithMirrors -Urls @($YoloUrl) -OutFile $yolo
        }
    } else {
        Write-Host "YOLO_ONNX_URL not set; skipping optional yolo.onnx download"
    }

    Get-ChildItem -Path $Destination | Select-Object Name, Length | Format-Table -AutoSize
} finally {
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
}
