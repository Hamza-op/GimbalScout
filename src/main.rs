#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod analyzer;
mod atomic_file;
mod cache;
mod cli;
mod config;
mod engine;
mod error;
mod gui;
mod media;
mod settings;
mod timeline;
mod xml_exporter;

#[cfg(windows)]
fn attach_parent_console() {
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    // SAFETY: Win32 AttachConsole takes a single u32 PID sentinel and returns 0
    // if no parent console exists (e.g. when launched from Explorer or piped).
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

fn main() {
    let cli_args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    if !cli_args.is_empty() {
        #[cfg(windows)]
        attach_parent_console();

        if let Err(err) = cli::run_from_args(&cli_args) {
            eprintln!("error: {err}");
            std::process::exit(err.exit_code());
        }
        return;
    }

    engine::init_tracing(false);

    if let Err(err) = gui::run_gui() {
        eprintln!("{err}");
        std::process::exit(err.exit_code());
    }
}
