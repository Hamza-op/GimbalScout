use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::mpsc;

use crate::atomic_file;
use crate::engine::{self, AnalyzeArgs, ProgressMsg, RunSummary};
use crate::error::{AppError, AppResult};
use crate::settings::PersistedSettings;

#[derive(Debug, Clone, PartialEq)]
pub enum CliAction {
    Help,
    Version,
    Analyze(CliOptions),
}

#[derive(Debug, Clone, PartialEq)]
pub struct CliOptions {
    pub input: PathBuf,
    pub output: PathBuf,
    pub enable_yolo: bool,
    pub include_audio: bool,
    pub max_select_seconds: f32,
    pub analysis_height: u32,
    pub analysis_fps: f32,
    pub window_seconds: f32,
    pub motion_threshold: f32,
    pub person_confidence: f32,
    pub max_files: Option<usize>,
    pub extensions: Option<String>,
    pub ffmpeg_bin: Option<PathBuf>,
    pub ffprobe_bin: Option<PathBuf>,
    pub yolo_model: Option<PathBuf>,
    pub summary_json: Option<PathBuf>,
    pub json_stdout: bool,
    pub verbose: bool,
}

pub fn usage_text() -> String {
    format!(
        "Video Tool (GimbalScout) v{version} — Headless CLI\n\
\n\
USAGE:\n\
  video-tool                          Launch desktop GUI\n\
  video-tool --input <DIR> [OPTIONS]  Run headless analysis & Premiere XML export\n\
\n\
OPTIONS:\n\
  -i, --input <DIR>             Input folder to scan recursively (or first positional arg)\n\
  -o, --output <DIR>            Output folder for analysis.premiere.xml & .cache/ (default: <DIR>)\n\
      --profile <NAME>          Preset: people (720p + YOLO, default) or movement (144p, no YOLO)\n\
      --yolo / --no-yolo        Explicitly enable or disable YOLO person detection\n\
      --include-audio           Include linked source audio in Premiere XML\n\
      --no-audio                Visual selects only (default)\n\
      --max-select <SECS>       Max peak-centered select length in seconds, 2..=30 (default: 8)\n\
      --analysis-fps <FPS>      Sampling FPS for motion analysis (default: 18)\n\
      --analysis-height <PX>    Decode height in pixels (default: 720 people / 144 movement)\n\
      --window <SECS>           Analysis window duration in seconds (default: 1.0)\n\
      --motion-threshold <VAL>  Motion threshold, 0 = Auto (default: 0)\n\
      --person-confidence <VAL> YOLO person confidence in 0..=1 (default: 0.42)\n\
      --workers <N>             Parallel worker count, 1..=8 (alias: --max-files)\n\
      --extensions <CSV>        Comma-separated video extensions\n\
      --ffmpeg <PATH>           Override ffmpeg binary path\n\
      --ffprobe <PATH>          Override ffprobe binary path\n\
      --yolo-model <PATH>       Override YOLO ONNX model path\n\
      --summary-json <PATH>     Atomically write RunSummary JSON to file\n\
      --json                    Print RunSummary JSON to stdout\n\
  -v, --verbose                 Enable debug logging\n\
  -h, --help                    Show this help text\n\
  -V, --version                 Show version\n",
        version = env!("CARGO_PKG_VERSION")
    )
}

pub fn parse_args(raw_args: &[OsString]) -> AppResult<CliAction> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut enable_yolo: Option<bool> = None;
    let mut include_audio = false;
    let mut max_select_seconds: f32 = 8.0;
    let mut analysis_height: Option<u32> = None;
    let mut analysis_fps: f32 = 18.0;
    let mut window_seconds: f32 = 1.0;
    let mut motion_threshold: f32 = 0.0;
    let mut person_confidence: f32 = 0.42;
    let mut max_files: Option<usize> = None;
    let mut extensions: Option<String> = None;
    let mut ffmpeg_bin: Option<PathBuf> = None;
    let mut ffprobe_bin: Option<PathBuf> = None;
    let mut yolo_model: Option<PathBuf> = None;
    let mut summary_json: Option<PathBuf> = None;
    let mut json_stdout = false;
    let mut verbose = false;

    let mut idx = 0usize;
    while idx < raw_args.len() {
        let arg = raw_args[idx].to_string_lossy();
        match arg.as_ref() {
            "-h" | "--help" => return Ok(CliAction::Help),
            "-V" | "--version" => return Ok(CliAction::Version),
            "--cli" => {}
            "-i" | "--input" => {
                input = Some(PathBuf::from(next_value(raw_args, &mut idx, &arg)?));
            }
            "-o" | "--output" => {
                output = Some(PathBuf::from(next_value(raw_args, &mut idx, &arg)?));
            }
            "--profile" => {
                let val = next_string(raw_args, &mut idx, &arg)?;
                match val.to_ascii_lowercase().as_str() {
                    "people" | "people+motion" => {
                        enable_yolo = Some(cfg!(feature = "yolo"));
                        if analysis_height.is_none() {
                            analysis_height = Some(720);
                        }
                    }
                    "movement" | "motion" => {
                        enable_yolo = Some(false);
                        if analysis_height.is_none() {
                            analysis_height = Some(144);
                        }
                    }
                    _ => {
                        return Err(AppError::Unsupported(format!(
                            "unknown --profile `{val}` (expected `people` or `movement`)"
                        )));
                    }
                }
            }
            "--yolo" => enable_yolo = Some(cfg!(feature = "yolo")),
            "--no-yolo" => enable_yolo = Some(false),
            "--include-audio" => include_audio = true,
            "--no-audio" => include_audio = false,
            "--max-select" => {
                max_select_seconds = parse_f32(&next_string(raw_args, &mut idx, &arg)?, &arg)?;
            }
            "--analysis-fps" => {
                analysis_fps = parse_f32(&next_string(raw_args, &mut idx, &arg)?, &arg)?;
            }
            "--analysis-height" => {
                analysis_height = Some(parse_u32(&next_string(raw_args, &mut idx, &arg)?, &arg)?);
            }
            "--window" => {
                window_seconds = parse_f32(&next_string(raw_args, &mut idx, &arg)?, &arg)?;
            }
            "--motion-threshold" => {
                motion_threshold = parse_f32(&next_string(raw_args, &mut idx, &arg)?, &arg)?;
            }
            "--person-confidence" => {
                person_confidence = parse_f32(&next_string(raw_args, &mut idx, &arg)?, &arg)?;
            }
            "--workers" | "--max-files" => {
                max_files = Some(parse_usize(&next_string(raw_args, &mut idx, &arg)?, &arg)?);
            }
            "--extensions" => {
                extensions = Some(next_string(raw_args, &mut idx, &arg)?);
            }
            "--ffmpeg" => {
                ffmpeg_bin = Some(PathBuf::from(next_value(raw_args, &mut idx, &arg)?));
            }
            "--ffprobe" => {
                ffprobe_bin = Some(PathBuf::from(next_value(raw_args, &mut idx, &arg)?));
            }
            "--yolo-model" => {
                yolo_model = Some(PathBuf::from(next_value(raw_args, &mut idx, &arg)?));
            }
            "--summary-json" => {
                summary_json = Some(PathBuf::from(next_value(raw_args, &mut idx, &arg)?));
            }
            "--json" => json_stdout = true,
            "-v" | "--verbose" => verbose = true,
            other if other.starts_with('-') => {
                return Err(AppError::Unsupported(format!(
                    "unknown CLI option `{other}` (run with --help for usage)"
                )));
            }
            _ => {
                if input.is_none() {
                    input = Some(PathBuf::from(&raw_args[idx]));
                } else {
                    return Err(AppError::Unsupported(format!(
                        "unexpected positional argument `{arg}`"
                    )));
                }
            }
        }
        idx += 1;
    }

    let input = input.ok_or_else(|| {
        AppError::Unsupported(
            "missing required --input <DIR> (run with --help for usage)".to_string(),
        )
    })?;
    let output = output.unwrap_or_else(|| input.clone());
    let enable_yolo = enable_yolo.unwrap_or(cfg!(feature = "yolo"));
    let analysis_height = analysis_height.unwrap_or(if enable_yolo { 720 } else { 144 });

    Ok(CliAction::Analyze(CliOptions {
        input,
        output,
        enable_yolo,
        include_audio,
        max_select_seconds,
        analysis_height,
        analysis_fps,
        window_seconds,
        motion_threshold,
        person_confidence,
        max_files,
        extensions,
        ffmpeg_bin,
        ffprobe_bin,
        yolo_model,
        summary_json,
        json_stdout,
        verbose,
    }))
}

pub fn run_from_args(raw_args: &[OsString]) -> AppResult<()> {
    match parse_args(raw_args)? {
        CliAction::Help => {
            print!("{}", usage_text());
            Ok(())
        }
        CliAction::Version => {
            println!("video-tool {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        CliAction::Analyze(opts) => run_analyze_cli(opts),
    }
}

fn run_analyze_cli(opts: CliOptions) -> AppResult<()> {
    engine::init_tracing(opts.verbose);

    let persisted = PersistedSettings::load()
        .ok()
        .flatten()
        .unwrap_or_default();

    let mut args = AnalyzeArgs {
        input: opts.input.clone(),
        output: opts.output.clone(),
        yolo_model: opts.yolo_model.clone(),
        enable_yolo: opts.enable_yolo,
        include_audio: opts.include_audio,
        max_select_seconds: opts.max_select_seconds,
        ffmpeg_bin: opts.ffmpeg_bin.clone(),
        ffprobe_bin: opts.ffprobe_bin.clone(),
        analysis_height: opts.analysis_height,
        analysis_fps: opts.analysis_fps,
        window_seconds: opts.window_seconds,
        motion_threshold: opts.motion_threshold,
        person_confidence: opts.person_confidence,
        max_files: opts.max_files,
        verbose: opts.verbose,
        persisted_settings: Some(persisted),
        ..AnalyzeArgs::default()
    };
    if let Some(ext) = opts.extensions {
        args.extensions = ext;
    }

    let (tx, rx) = mpsc::channel::<ProgressMsg>();
    let quiet_progress = opts.json_stdout && !opts.verbose;
    let progress_thread = std::thread::spawn(move || {
        let mut total = 0usize;
        let mut done = 0usize;
        while let Ok(msg) = rx.recv() {
            match msg {
                ProgressMsg::Preparing { phase } if !quiet_progress => {
                    eprintln!("[scout] {phase}");
                }
                ProgressMsg::Discovered { total: t } => {
                    total = t;
                }
                ProgressMsg::DiscoveryFinished { total: t } => {
                    total = t;
                    if !quiet_progress {
                        eprintln!("[scout] Discovered {total} file(s)");
                    }
                }
                ProgressMsg::FileFinished {
                    path,
                    ok,
                    segments,
                    from_cache,
                    ..
                } => {
                    done += 1;
                    if !quiet_progress {
                        let name = path
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("clip");
                        let tag = if !ok {
                            "FAILED"
                        } else if from_cache {
                            "cached"
                        } else {
                            "analyzed"
                        };
                        eprintln!("[scout] ({done}/{total}) {name}: {tag} ({segments} seg)");
                    }
                }
                _ => {}
            }
        }
    });

    let result = engine::run_analyze(args, Some(tx));
    let _ = progress_thread.join();
    let summary = result?;

    if let Some(ref summary_path) = opts.summary_json {
        write_summary_json(summary_path, &summary)?;
    }

    if opts.json_stdout {
        let payload = serde_json::to_string_pretty(&summary)
            .map_err(|e| AppError::Message(format!("failed to serialize summary JSON: {e}")))?;
        println!("{payload}");
    } else {
        let xml_display = summary
            .output_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<none>".to_string());
        println!(
            "Analyzed {}/{} files ({} cached, {} failed) | {} selects ({:.1}s) | XML: {}",
            summary.files_analyzed,
            summary.files_scanned,
            summary.cached_files,
            summary.failed_files,
            summary.exported_segments,
            summary.selected_duration_seconds,
            xml_display
        );
    }

    Ok(())
}

fn write_summary_json(path: &std::path::Path, summary: &RunSummary) -> AppResult<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let bytes = serde_json::to_vec_pretty(summary)
        .map_err(|e| AppError::Message(format!("failed to serialize summary JSON: {e}")))?;
    atomic_file::write_bytes(path, &bytes)
}

fn next_value<'a>(args: &'a [OsString], idx: &mut usize, flag: &str) -> AppResult<&'a OsString> {
    let next = *idx + 1;
    if next >= args.len() {
        return Err(AppError::Unsupported(format!(
            "option `{flag}` requires a value"
        )));
    }
    *idx = next;
    Ok(&args[next])
}

fn next_string(args: &[OsString], idx: &mut usize, flag: &str) -> AppResult<String> {
    Ok(next_value(args, idx, flag)?.to_string_lossy().into_owned())
}

fn parse_f32(raw: &str, flag: &str) -> AppResult<f32> {
    raw.parse::<f32>().map_err(|_| {
        AppError::Unsupported(format!("invalid floating-point value `{raw}` for `{flag}`"))
    })
}

fn parse_u32(raw: &str, flag: &str) -> AppResult<u32> {
    raw.parse::<u32>()
        .map_err(|_| AppError::Unsupported(format!("invalid integer value `{raw}` for `{flag}`")))
}

fn parse_usize(raw: &str, flag: &str) -> AppResult<usize> {
    raw.parse::<usize>()
        .map_err(|_| AppError::Unsupported(format!("invalid integer value `{raw}` for `{flag}`")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os_args(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn parses_help_and_version() {
        assert_eq!(parse_args(&os_args(&["--help"])).unwrap(), CliAction::Help);
        assert_eq!(parse_args(&os_args(&["-h"])).unwrap(), CliAction::Help);
        assert_eq!(
            parse_args(&os_args(&["--version"])).unwrap(),
            CliAction::Version
        );
        assert_eq!(parse_args(&os_args(&["-V"])).unwrap(), CliAction::Version);
    }

    #[test]
    fn parses_defaults_and_output_fallback() {
        let action = parse_args(&os_args(&["--input", "D:/shoot"])).unwrap();
        let CliAction::Analyze(opts) = action else {
            panic!("expected Analyze action");
        };
        assert_eq!(opts.input, PathBuf::from("D:/shoot"));
        assert_eq!(opts.output, PathBuf::from("D:/shoot"));
        assert_eq!(opts.enable_yolo, cfg!(feature = "yolo"));
        assert_eq!(
            opts.analysis_height,
            if cfg!(feature = "yolo") { 720 } else { 144 }
        );
        assert!(!opts.include_audio);
        assert!((opts.max_select_seconds - 8.0).abs() < f32::EPSILON);
    }

    #[test]
    fn movement_profile_disables_yolo_and_sets_144p() {
        let action =
            parse_args(&os_args(&["D:/shoot", "--profile", "movement", "--include-audio"]))
                .unwrap();
        let CliAction::Analyze(opts) = action else {
            panic!("expected Analyze action");
        };
        assert!(!opts.enable_yolo);
        assert_eq!(opts.analysis_height, 144);
        assert!(opts.include_audio);
    }

    #[test]
    fn parses_all_tuning_and_summary_flags() {
        let action = parse_args(&os_args(&[
            "--cli",
            "-i",
            "D:/in",
            "-o",
            "D:/out",
            "--max-select",
            "6.5",
            "--analysis-fps",
            "12",
            "--analysis-height",
            "540",
            "--window",
            "1.5",
            "--motion-threshold",
            "1.25",
            "--person-confidence",
            "0.5",
            "--workers",
            "3",
            "--summary-json",
            "D:/out/summary.json",
            "--json",
            "-v",
        ]))
        .unwrap();
        let CliAction::Analyze(opts) = action else {
            panic!("expected Analyze action");
        };
        assert_eq!(opts.input, PathBuf::from("D:/in"));
        assert_eq!(opts.output, PathBuf::from("D:/out"));
        assert_eq!(opts.analysis_height, 540);
        assert_eq!(opts.max_files, Some(3));
        assert_eq!(opts.summary_json, Some(PathBuf::from("D:/out/summary.json")));
        assert!(opts.json_stdout);
        assert!(opts.verbose);
    }

    #[test]
    fn rejects_missing_input_and_unknown_flags() {
        assert!(parse_args(&os_args(&["--no-yolo"])).is_err());
        assert!(parse_args(&os_args(&["--input", "D:/in", "--bogus"])).is_err());
        assert!(parse_args(&os_args(&["--input"])).is_err());
    }

    #[test]
    fn run_summary_serializes_to_json() {
        let summary = RunSummary {
            files_scanned: 5,
            files_analyzed: 5,
            cached_files: 2,
            exported_segments: 5,
            selected_duration_seconds: 32.5,
            output_path: Some(PathBuf::from("D:/out/analysis.premiere.xml")),
            ..RunSummary::default()
        };
        let encoded = serde_json::to_string(&summary).unwrap();
        assert!(encoded.contains("\"files_analyzed\":5"));
        assert!(encoded.contains("analysis.premiere.xml"));
    }
}
