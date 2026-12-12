# Video Tool

Desktop video analysis tool written in Rust.

The default profile is accuracy-first for wedding footage: 18fps motion
sampling, automatic per-clip motion thresholds, half-window overlap, and
temporal person evidence when YOLO is enabled. It is deliberately conservative
about operator shake and tolerant of brief subject-detection dropouts.

## What the analysis produces

The analyser:

1. Decodes a lightweight analysis stream with FFmpeg (the source media is never
   re-encoded).
2. Estimates global camera motion from a grid of tracked textured patches using
   a robust affine model. Local subject movement, exposure changes, and flashes
   are rejected rather than treated as camera moves.
3. Measures temporal direction/speed consistency so a smooth gimbal move is
   separated from a short handheld jerk.
4. Samples YOLO several times per analysis window and combines the evidence,
   instead of deciding from one centre frame.
5. Scores exposure, clipping, contrast, and edge detail on the existing motion
   thumbnail, then centers each select on the strongest usable moment.
6. Merges overlapping windows, adds edit handles, and writes Premiere-compatible
   XML with source-accurate in/out points.

Raw analysis windows are cached beside the selected input folder. Cache entries are
validated against the source metadata, analysis settings, and the full SHA-256
digest of the model. Moving an unchanged model does not discard useful cache
data, while replacing its content always invalidates affected entries. Editorial
changes such as select length and optional audio export reuse that cache without
decoding or running YOLO again.

### Profiles

- **Movement**: a 144px grayscale / 18fps stream optimized for camera motion.
- **People + Motion**: 720px / 18fps with the bundled YOLO model when subjects
  matter. Camera motion is still evaluated on a normalized 144px thumbnail.

Both profiles export one highest-scoring select from every analyzed video, so
no source clip disappears from the Premiere workflow. Advanced controls expose
the maximum select length (8 seconds by default), motion threshold,
analysis-window duration, and worker count when tuning is needed. Short
detections receive up to one second of context on each side; long detections are
trimmed around their strongest original analysis window.

Sources longer than 90 seconds are protected as continuous-event footage. They
bypass motion/person analysis, ignore the select-length limit, and are exported
from their first frame through their final frame with linked source audio when an
audio stream is available. The XML exporter enforces this rule again, so older
cached detections cannot accidentally trim a protected clip. A source of exactly
90 seconds still uses the normal selection workflow.

Source audio is optional and off by default. Enabling **Include source audio**
adds linked audio clipitems for sources that contain audio while preserving the
fast visual-selects workflow for normal runs.

The motion threshold should normally remain **Auto**. A fixed threshold is
available for matching a known camera or shooting style. Auto is calculated per
source clip: sustained low-speed movement receives a lower noise floor, while
fast movement is capped so it cannot normalize its own useful signal away.

### Premiere clip colors

Every exported select has an explicit Premiere label:

| Select type | Premiere label |
| --- | --- |
| Static fallback | Cerulean |
| Static subject | Caribbean |
| Slow motion | Iris |
| Pan/tilt | Forest |
| Zoom | Mango |
| Roll | Lavender |
| Complex move | Rose |
| Preserved original (>90 seconds) | Yellow |

When source audio is included, its Premiere clipitem receives the same label as
the linked video clipitem so the pair stays visually grouped in the timeline.

The exporter validates the complete XML in memory and replaces the previous
file atomically. Missing or invalid source selections cause an error and leave
the last known-good XML untouched. The latest successful result and its
statistics survive app restarts, with actions to open the XML, reveal it in the
file browser, or copy its path.

## Headless CLI

Launch with no arguments to open the desktop GUI, or pass `--input` to run
headlessly for automated editing workflows:

```powershell
# People + Motion (720p + embedded YOLO) and write structured summary JSON
video-tool-windows-x64.exe --input "D:\shoot\walima" --output "D:\shoot\walima\_gimbalscout" --summary-json "D:\shoot\walima\_gimbalscout\summary.json"

# Movement-only fast profile (144p, no YOLO) with linked source audio
video-tool-windows-x64.exe --input "D:\shoot\walima" --profile movement --include-audio --max-select 6
```

Run `video-tool-windows-x64.exe --help` for all options.

## CPU compatibility

The normal release uses ONNX Runtime's CPU provider and Rust's standard x64
target. It does not enable `target-cpu=native`, AVX-only code, or vendor-specific
Intel/AMD paths. Supported AMD and Intel x64 processors therefore use the same
portable code path. GPU providers remain optional build features; a GPU is not
required. A build without YOLO is also supported with
`--no-default-features`.

## Release workflow

GitHub Actions publishes stable release builds when you push a tag that starts
with `v`. The workflow explicitly sets `prerelease: false` and removes legacy
`ci-*` releases before publishing.

Example:

```powershell
git tag v0.1.0
git push origin v0.1.0
```

The workflow builds release binaries for:

- Windows
- Linux

Release assets are uploaded to the matching GitHub Release automatically.

## Runtime dependency note

Release workflow builds use the default feature set: embedded assets plus CPU YOLO.
The YOLO model is committed as `assets/yolo.onnx`, so GitHub Actions does not need a
separate secret just to build releases.

Release assets include FFmpeg tools:

- Windows embeds `ffmpeg.exe` and `ffprobe.exe` into `video-tool.exe` as a compressed
  archive during CI by running `scripts/download_tools.ps1` before compiling. On first
  setup/run, the tools are extracted under the app config directory.
- Linux releases are published as `video-tool-linux-x64.AppImage` and include
  `tools/ffmpeg` and `tools/ffprobe` inside the AppImage.
- YOLO is embedded into all release binaries from `assets/yolo.onnx`.

Linux packages still assume the normal desktop GUI libraries available on common
desktop distributions. FFmpeg itself is bundled.

Local developer builds still use default features: embedded assets plus CPU YOLO. GPU
providers such as DirectML are opt-in, for example:

```powershell
cargo build --release --features directml
```
