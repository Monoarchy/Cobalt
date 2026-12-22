use anyhow::Result;
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Gauge, List, ListItem, ListState, Paragraph, Wrap},
    Frame, Terminal,
};
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::config::{
    default_lora_adapters_dir, default_models_dir_for_engine, discover_lora_adapters, expand_tilde,
    EngineCategory, EngineKind, HomeCategory, KvCacheType, NgramStorageMode, SavedModelConfig,
};
use crate::engines::{detect_engines, DetectedEngine};
use crate::hwdb::{recommended_engines_for_model, ModelEngineOption};
use crate::memdb::{
    ctx_stop_index, estimate_context_memory, estimate_context_memory_with_kv, CTX_STOPS,
};
use crate::models::{
    discover_models_for_home_category, format_bytes, DiscoveredModel,
};
use crate::monitor::{sample_metrics, SystemMetrics};
use crate::proxy::AppState;
use crate::session::{SessionScreen, SessionSnapshot};

/// 20-pixel clockwise perimeter of the inner 6x6 square (x=2..=7, y=2..=7)
/// around the 2x2 center (4..=5, 4..=5) — exact 10x10 SVG logo (= 5 terminal rows).
const INNER_PERIMETER: [(usize, usize); 20] = [
    (2, 2),
    (3, 2),
    (4, 2),
    (5, 2),
    (6, 2),
    (7, 2),
    (7, 3),
    (7, 4),
    (7, 5),
    (7, 6),
    (7, 7),
    (6, 7),
    (5, 7),
    (4, 7),
    (3, 7),
    (2, 7),
    (2, 6),
    (2, 5),
    (2, 4),
    (2, 3),
];

/// "COBALT" block lettering (35 cols x 5 rows) — matches Cobalt Agent logo
const WORDMARK_ART: [&str; 5] = [
    "▄████ ▄███▄ ████▄ ▄███▄ █     █████",
    "█     █   █ █   █ █   █ █       █  ",
    "█     █   █ ████  █████ █       █  ",
    "█     █   █ █   █ █   █ █       █  ",
    "▀████ ▀███▀ ████▀ █   █ █████   █  ",
];

/// Cobalt Blue (#3B82F6) + Cream (#F0E6D2)
const COBALT_COG_COLOR: Color = Color::Rgb(59, 130, 246); // #3B82F6 Cobalt blue
const COBALT_WORD_COLOR: Color = Color::Rgb(59, 130, 246); // #3B82F6 bright cobalt blue
const LOGO_CREAM_COLOR: Color = Color::Rgb(240, 230, 210); // #F0E6D2 cream

fn build_svg_grid(step: usize) -> [[Option<Color>; 10]; 10] {
    let mut grid = [[None; 10]; 10];
    for x in 2..8 {
        grid[0][x] = Some(COBALT_WORD_COLOR);
        grid[1][x] = Some(COBALT_WORD_COLOR);
        grid[8][x] = Some(COBALT_WORD_COLOR);
        grid[9][x] = Some(COBALT_WORD_COLOR);
    }
    for row in &mut grid[1..9] {
        row[1] = Some(COBALT_WORD_COLOR);
        row[8] = Some(COBALT_WORD_COLOR);
    }
    for row in &mut grid[4..6] {
        row[4..6].fill(Some(LOGO_CREAM_COLOR));
    }
    let shift = step % 5;
    for bar in 0..4 {
        let base = (2 + bar * 5 + shift) % 20;
        let next = (base + 1) % 20;
        let (x0, y0) = INNER_PERIMETER[base];
        let (x1, y1) = INNER_PERIMETER[next];
        grid[y0][x0] = Some(LOGO_CREAM_COLOR);
        grid[y1][x1] = Some(LOGO_CREAM_COLOR);
    }
    grid
}

/// 12-pixel clockwise inner perimeter for the 6x6 mini corner icon (= 3 terminal rows).
const MINI_PERIMETER: [(usize, usize); 12] = [
    (1, 1),
    (2, 1),
    (3, 1),
    (4, 1),
    (4, 2),
    (4, 3),
    (4, 4),
    (3, 4),
    (2, 4),
    (1, 4),
    (1, 3),
    (1, 2),
];

fn build_mini_svg_grid(step: usize) -> [[Option<Color>; 6]; 6] {
    let mut grid = [[None; 6]; 6];
    for x in 1..5 {
        grid[0][x] = Some(COBALT_WORD_COLOR);
        grid[5][x] = Some(COBALT_WORD_COLOR);
    }
    for row in &mut grid[1..5] {
        row[0] = Some(COBALT_WORD_COLOR);
        row[5] = Some(COBALT_WORD_COLOR);
    }
    for row in &mut grid[2..4] {
        row[2..4].fill(Some(LOGO_CREAM_COLOR));
    }
    let shift = step % 3;
    for bar in 0..4 {
        let idx = (1 + bar * 3 + shift) % 12;
        let (x, y) = MINI_PERIMETER[idx];
        grid[y][x] = Some(LOGO_CREAM_COLOR);
    }
    grid
}

fn mini_svg_row_spans(grid: &[[Option<Color>; 6]; 6], pair_row: usize) -> Vec<Span<'static>> {
    let top = &grid[pair_row * 2];
    let bot = &grid[pair_row * 2 + 1];
    let mut spans = Vec::with_capacity(6);
    for x in 0..6 {
        let span = match (top[x], bot[x]) {
            (None, None) => Span::raw(" "),
            (Some(t), None) => Span::styled("▀", Style::default().fg(t)),
            (None, Some(b)) => Span::styled("▄", Style::default().fg(b)),
            (Some(t), Some(b)) if t == b => Span::styled("█", Style::default().fg(t)),
            (Some(t), Some(b)) => Span::styled("▀", Style::default().fg(t).bg(b)),
        };
        spans.push(span);
    }
    spans
}

fn svg_row_spans(grid: &[[Option<Color>; 10]; 10], pair_row: usize) -> Vec<Span<'static>> {
    let top = &grid[pair_row * 2];
    let bot = &grid[pair_row * 2 + 1];
    let mut spans = Vec::with_capacity(10);
    for x in 0..10 {
        let span = match (top[x], bot[x]) {
            (None, None) => Span::raw(" "),
            (Some(t), None) => Span::styled("▀", Style::default().fg(t)),
            (None, Some(b)) => Span::styled("▄", Style::default().fg(b)),
            (Some(t), Some(b)) if t == b => Span::styled("█", Style::default().fg(t)),
            (Some(t), Some(b)) => Span::styled("▀", Style::default().fg(t).bg(b)),
        };
        spans.push(span);
    }
    spans
}
const COLOR_BG: Color = Color::Rgb(10, 10, 10); // #0a0a0a darkStep1
const COLOR_BG_PANEL: Color = Color::Rgb(20, 20, 20); // #141414 darkStep2
const COLOR_BORDER: Color = Color::Rgb(72, 72, 72); // #484848 darkStep7
const COLOR_PRIMARY: Color = Color::Rgb(96, 165, 250); // #60a5fa bright cobalt-sky
const COLOR_TEXT_MUTED: Color = Color::Rgb(128, 128, 128); // #808080 darkStep11
const COLOR_TEXT: Color = Color::Rgb(238, 238, 238); // #eeeeee darkStep12
const COLOR_ACCENT: Color = Color::Rgb(157, 124, 216); // #9d7cd8 darkAccent
const COLOR_WARNING: Color = Color::Rgb(245, 167, 66); // #f5a742 darkOrange
const COLOR_SUCCESS: Color = Color::Rgb(127, 216, 143); // #7fd88f darkGreen
const COLOR_DANGER: Color = Color::Rgb(224, 92, 92); // #e05c5c red
const COLOR_INFO: Color = Color::Rgb(86, 182, 194); // #56b6c2 darkCyan

#[expect(
    clippy::cast_precision_loss,
    reason = "Display-only conversion; byte/MiB counters are well within f64 exact integer range"
)]
const fn u64_to_f64_display(v: u64) -> f64 {
    v as f64
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Percentage is clamped to 0.0..=100.0 before converting to u16 for ratatui Gauge"
)]
const fn pct_to_u16(pct: f32) -> u16 {
    pct.clamp(0.0, 100.0).round() as u16
}

fn format_mib_gib(mib: u64) -> String {
    format!("{:.2} GiB ({mib} MiB)", u64_to_f64_display(mib) / 1024.0)
}

fn format_tokens(ctx_size: u32) -> String {
    let k = ctx_size / 1024;
    let s = ctx_size.to_string();
    let mut with_commas = String::new();
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 {
            with_commas.push(',');
        }
        with_commas.push(ch);
    }
    let formatted: String = with_commas.chars().rev().collect();
    format!("{formatted} tokens ({k}K)")
}

fn render_slider_line(stop_idx: usize, width: usize, ram_offload: bool) -> Line<'static> {
    let max_idx = CTX_STOPS.len().saturating_sub(1).max(1);
    let knob_pos = (stop_idx * width.saturating_sub(1)) / max_idx;
    let filled = "█".repeat(knob_pos);
    let empty = "─".repeat(width.saturating_sub(1).saturating_sub(knob_pos));
    let fill_color = if ram_offload {
        COLOR_WARNING
    } else {
        COLOR_SUCCESS
    };
    Line::from(vec![
        Span::styled("  [", Style::default().fg(COLOR_BORDER)),
        Span::styled(filled, Style::default().fg(fill_color)),
        Span::styled(
            "●",
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(empty, Style::default().fg(COLOR_BORDER)),
        Span::styled("]", Style::default().fg(COLOR_BORDER)),
    ])
}

#[derive(Debug, Clone, PartialEq)]
enum Screen {
    FirstTimeHardwareScan,
    SetupEngineCategory,
    SetupEngineInstall {
        engine: EngineKind,
        size_gb: f32,
    },
    SetupEngineUninstall,
    SetupEngineUninstallConfirm {
        engine: EngineKind,
        size_bytes: u64,
    },
    SetupEngine,
    SetupModelsDir,
    Dashboard,
    LaunchPopup {
        model_id: String,
    },
    LoraPicker {
        model_id: String,
    },
    SelectContext {
        model_id: String,
    },
    SelectAudioMemory {
        model_id: String,
    },
    EngramQuestion {
        model_id: String,
        start_after_save: bool,
    },
    ModelConfig {
        model_id: String,
    },
    DownloadCatalog,
    DownloadQuants {
        family_id: String,
    },
}

const TTS_SCENES: &[(&str, &str)] = &[
    ("Quiet room", "Audio is recorded from a quiet room."),
    (
        "Studio mic",
        "Audio is recorded in a treated studio with a close condenser microphone.",
    ),
    (
        "Warm podcast",
        "Warm conversational podcast recording with crisp vocal presence.",
    ),
    (
        "Expressive",
        "Expressive, natural storytelling delivery in a quiet room.",
    ),
    (
        "Outdoor",
        "Natural voice recorded outdoors with faint ambient air.",
    ),
];
const TTS_TOPK_STOPS: &[u32] = &[0, 20, 50, 100];
const TTS_RAS_STOPS: &[u32] = &[0, 5, 7, 10];

fn discover_tts_voices() -> Vec<String> {
    let mut voices = vec!["random".to_string(), "none".to_string()];
    let voices_dir = crate::config::home_dir().join("cobalt-server/voices");
    let mut found = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&voices_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "wav" | "mp3" | "flac" | "ogg") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    found.push(stem.to_string());
                }
            }
        }
    }
    found.sort_by_key(|s| s.to_ascii_lowercase());
    voices.extend(found);
    voices
}

fn installed_engines_only(cfg: &crate::config::CobaltServerConfig) -> Vec<DetectedEngine> {
    let all = detect_engines(cfg);
    let inst: Vec<DetectedEngine> = all.iter().filter(|e| e.installed).cloned().collect();
    if inst.is_empty() {
        all
    } else {
        inst
    }
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "TUI screen, modal, and panel toggle flags live directly on TuiApp state"
)]
struct TuiApp {
    state: Arc<AppState>,
    screen: Screen,
    engines: Vec<DetectedEngine>,
    engine_list_state: ListState,
    selected_engine: EngineKind,
    active_home_category: HomeCategory,
    home_cat_state: ListState,
    models_dir_input: String,
    setup_ctx_idx: usize,
    setup_kv_cache: KvCacheType,
    context_modal_focus: usize, // 0 = KV Cache (fp16/q8/q4), 1 = Context Window slider
    models: Vec<DiscoveredModel>,
    model_list_state: ListState,
    engram_list_state: ListState,
    engram_options: Vec<(String, Option<PathBuf>)>,
    config_cursor: usize,
    launch_focus: usize, // 0 = Engine, 1 = LoRA Adapters, 2 = Back (red), 3 = Run (green)
    launch_engine_options: Vec<ModelEngineOption>,
    launch_engine_idx: usize,
    audio_cpu_only: bool,
    audio_vram_limit_mib: u64,
    audio_ram_limit_mib: u64,
    audio_modal_focus: usize, // 0 = Compute Mode, 1 = VRAM slider, 2 = RAM slider
    lora_available: Vec<PathBuf>,
    lora_selected: Vec<PathBuf>,
    lora_cursor: usize,
    // TTS Studio panel state (shown on Dashboard when a TTS engine is active)
    tts_panel_focused: bool,
    tts_row: usize, // 0=Speak input, 1=Voice list, 2=Temp, 3=Top-P, 4=Top-K, 5=RAS, 6=Scene, 7=Stream
    tts_voice_picking: bool,
    tts_voices: Vec<String>,
    tts_voice_idx: usize,
    tts_voice_cursor: usize,
    tts_input: String,
    tts_temp_tenths: u32, // 1 => 0.1
    tts_top_p_pct: u32,   // 96 => 0.96
    tts_top_k_idx: usize, // 2 => 50
    tts_ras_idx: usize,   // 2 => 7
    tts_scene_idx: usize, // 0 => Quiet room
    tts_stream: bool,
    tts_status: String,
    // First-time hardware scan & Setup Inference Engines wizard
    hw: crate::hwdb::HardwareProfile,
    setup_cat_idx: usize, // 0=LLM, 1=STT, 2=TTS
    setup_rec_idx: usize,
    install_confirm_yes: bool,
    install_status: String,
    uninstall_engines: Vec<crate::engines::InstalledEngineInfo>,
    uninstall_idx: usize,
    uninstall_confirm_yes: bool,
    // Download Supported Models browser
    dl_catalog: Vec<crate::catalog::CatalogFamily>,
    dl_installed: std::collections::HashMap<String, bool>,
    dl_uncensored: bool,
    dl_family_idx: usize, // 0 = [ ] Uncensored checkbox, 1.. = family index + 1
    dl_quant_state: ListState,
    dl_ctx_size: u32,
    dl_kv_cache: KvCacheType,
    dl_kv_offload_ram: bool,
    dl_last_finished_id: Option<String>,
    metrics: SystemMetrics,
    last_metrics_tick: Instant,
    status_banner: String,
    hostname: String,
    confirm_exit: bool,
}

impl TuiApp {
    fn from_session_screen(s: SessionScreen) -> Screen {
        match s {
            SessionScreen::FirstTimeHardwareScan => Screen::FirstTimeHardwareScan,
            SessionScreen::SetupEngineCategory => Screen::SetupEngineCategory,
            SessionScreen::SetupEngineInstall { engine, size_gb } => {
                Screen::SetupEngineInstall { engine, size_gb }
            }
            SessionScreen::SetupEngine => Screen::SetupEngine,
            SessionScreen::SetupModelsDir => Screen::SetupModelsDir,
            SessionScreen::Dashboard => Screen::Dashboard,
            SessionScreen::LaunchPopup { model_id } => Screen::LaunchPopup { model_id },
            SessionScreen::LoraPicker { model_id } => Screen::LoraPicker { model_id },
            SessionScreen::SelectContext { model_id } => Screen::SelectContext { model_id },
            SessionScreen::SelectAudioMemory { model_id } => {
                Screen::SelectAudioMemory { model_id }
            }
            SessionScreen::EngramQuestion {
                model_id,
                start_after_save,
            } => Screen::EngramQuestion {
                model_id,
                start_after_save,
            },
            SessionScreen::ModelConfig { model_id } => Screen::ModelConfig { model_id },
            SessionScreen::DownloadCatalog => Screen::DownloadCatalog,
            SessionScreen::DownloadQuants { family_id } => Screen::DownloadQuants { family_id },
        }
    }

    fn apply_session(&mut self, snap: SessionSnapshot) {
        self.screen = Self::from_session_screen(snap.screen);
        self.selected_engine = snap.selected_engine;
        let hc = snap
            .active_home_category
            .unwrap_or_else(|| HomeCategory::from_engine(snap.selected_engine));
        self.active_home_category = hc;
        let hc_pos = HomeCategory::all()
            .iter()
            .position(|c| *c == hc)
            .unwrap_or(0);
        self.home_cat_state.select(Some(hc_pos));
        if let Some(pos) = self
            .engines
            .iter()
            .position(|e| e.kind == snap.selected_engine)
        {
            self.engine_list_state.select(Some(pos));
        }
        self.models_dir_input = snap.models_dir_input;
        self.setup_ctx_idx = snap.setup_ctx_idx.min(CTX_STOPS.len().saturating_sub(1));
        self.setup_kv_cache = snap.setup_kv_cache;
        self.setup_cat_idx = snap.setup_cat_idx;
        self.setup_rec_idx = snap.setup_rec_idx;
        self.install_status = snap.install_status;
        let cfg_snapshot = self.state.config.read().clone();
        self.lora_available = discover_lora_adapters(&cfg_snapshot);
        self.lora_selected = snap.lora_selected;
        self.tts_voice_idx = snap
            .tts_voice_idx
            .min(self.tts_voices.len().saturating_sub(1));
        self.tts_input = snap.tts_input;
        self.tts_temp_tenths = snap.tts_temp_tenths;
        self.tts_top_p_pct = snap.tts_top_p_pct;
        self.tts_top_k_idx = snap.tts_top_k_idx;
        self.tts_ras_idx = snap.tts_ras_idx;
        self.tts_scene_idx = snap.tts_scene_idx;
        self.tts_stream = snap.tts_stream;
        self.tts_status = snap.tts_status;
        self.status_banner = snap.status_banner;
        if let Some(ref mid) = snap.selected_model_id {
            if let Some(idx) = self.models.iter().position(|m| &m.id == mid) {
                self.model_list_state.select(Some(idx));
            }
        }
        // Populate engram options if resuming inside EngramQuestion
        if let Screen::EngramQuestion {
            ref model_id,
            start_after_save,
        } = self.screen.clone()
        {
            if let Some(m) = self.models.iter().find(|m| &m.id == model_id).cloned() {
                self.open_engram_question(&m, start_after_save);
            }
        }
    }

    fn new(state: Arc<AppState>, force_setup: bool) -> Self {
        let cfg = state.config.read().clone();
        let engines = installed_engines_only(&cfg);
        let selected_engine = engines.iter().find(|e| e.kind == cfg.engine).map_or_else(
            || engines.first().map_or(cfg.engine, |e| e.kind),
            |e| e.kind,
        );
        let mut engine_list_state = ListState::default();
        let default_eng_idx = engines
            .iter()
            .position(|e| e.kind == selected_engine)
            .unwrap_or(0);
        engine_list_state.select(Some(default_eng_idx));

        let active_home_category = HomeCategory::from_engine(cfg.engine);
        let mut home_cat_state = ListState::default();
        let hc_idx = HomeCategory::all()
            .iter()
            .position(|c| *c == active_home_category)
            .unwrap_or(0);
        home_cat_state.select(Some(hc_idx));
        let models = discover_models_for_home_category(&cfg, active_home_category);
        let mut model_list_state = ListState::default();
        if !models.is_empty() {
            model_list_state.select(Some(0));
        }

        // First-time setup (or `cobalt-server setup`) runs the Hardware Scan & Engine Setup wizard.
        // Normal launches go straight to the installed engine picker.
        let hw = if !cfg.setup_complete || force_setup {
            crate::hwdb::scan_and_save_hardware()
        } else {
            crate::hwdb::load_or_scan_hardware()
        };
        let screen = if !cfg.setup_complete || force_setup {
            Screen::FirstTimeHardwareScan
        } else {
            Screen::SetupEngine
        };

        let models_dir_input = if cfg.setup_complete {
            cfg.models_dir.display().to_string()
        } else {
            default_models_dir_for_engine(selected_engine)
                .display()
                .to_string()
        };

        let hostname = std::fs::read_to_string("/etc/hostname")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "debian".to_string());

        Self {
            state,
            screen,
            engines,
            engine_list_state,
            selected_engine,
            active_home_category,
            home_cat_state,
            models_dir_input,
            setup_ctx_idx: ctx_stop_index(cfg.ctx_size),
            setup_kv_cache: KvCacheType::Fp16,
            context_modal_focus: 1,
            models,
            model_list_state,
            engram_list_state: ListState::default(),
            engram_options: Vec::new(),
            config_cursor: 0,
            launch_focus: 3,
            launch_engine_options: Vec::new(),
            launch_engine_idx: 0,
            audio_cpu_only: false,
            audio_vram_limit_mib: 0,
            audio_ram_limit_mib: 0,
            audio_modal_focus: 0,
            lora_available: Vec::new(),
            lora_selected: Vec::new(),
            lora_cursor: 0,
            tts_panel_focused: false,
            tts_row: 0,
            tts_voice_picking: false,
            tts_voices: discover_tts_voices(),
            tts_voice_idx: 0,
            tts_voice_cursor: 0,
            tts_input: String::new(),
            tts_temp_tenths: 1,
            tts_top_p_pct: 96,
            tts_top_k_idx: 2,
            tts_ras_idx: 2,
            tts_scene_idx: 0,
            tts_stream: true,
            tts_status: "Type text & press Enter to speak (voice: random)".into(),
            hw,
            setup_cat_idx: 0,
            setup_rec_idx: 0,
            install_confirm_yes: true,
            install_status: String::new(),
            uninstall_engines: Vec::new(),
            uninstall_idx: 0,
            uninstall_confirm_yes: false,
            dl_catalog: Vec::new(),
            dl_installed: std::collections::HashMap::new(),
            dl_uncensored: false,
            dl_family_idx: 1,
            dl_quant_state: ListState::default(),
            dl_ctx_size: 65_536,
            dl_kv_cache: KvCacheType::Q8,
            dl_kv_offload_ram: false,
            dl_last_finished_id: None,
            metrics: sample_metrics(),
            last_metrics_tick: Instant::now(),
            status_banner: "Ready — press Enter on a model to start, or 'c' for /modelconfig"
                .into(),
            hostname,
            confirm_exit: false,
        }
    }

    fn open_download_catalog(&mut self) {
        let cfg = self.state.config.read().clone();
        let cat = cfg.engine.category();
        let all = self.state.downloads.catalog();
        self.dl_installed = crate::catalog::installed_map_for_catalog(&cfg, &all);
        self.dl_catalog = all.into_iter().filter(|f| f.category == cat).collect();
        let has_unc = self.dl_catalog.iter().any(|f| f.has_uncensored_variant);
        self.dl_family_idx = if has_unc {
            1.min(self.dl_catalog.len())
        } else {
            0
        };
        self.screen = Screen::DownloadCatalog;
    }

    fn open_download_quants(&mut self, family_id: String) {
        if let Some(fam) = self.dl_catalog.iter().find(|f| f.id == family_id) {
            self.dl_ctx_size = fam.default_ctx_size;
            self.dl_kv_cache = fam.default_kv_cache;
            self.dl_kv_offload_ram = false;
            let v = fam.variant(self.dl_uncensored);
            let rec_idx = v.quants.iter().position(|q| q.recommended).unwrap_or(0);
            self.dl_quant_state.select(Some(rec_idx));
        }
        self.screen = Screen::DownloadQuants { family_id };
    }

    fn refresh_models(&mut self) {
        let cfg = self.state.config.read().clone();
        self.models = discover_models_for_home_category(&cfg, self.active_home_category);
        if self.models.is_empty() {
            self.model_list_state.select(None);
        } else if self.model_list_state.selected().is_none() {
            self.model_list_state.select(Some(0));
        } else if let Some(sel) = self.model_list_state.selected() {
            if sel >= self.models.len() {
                self.model_list_state.select(Some(self.models.len() - 1));
            }
        }
    }

    fn open_engram_question(&mut self, model: &DiscoveredModel, start_after_save: bool) {
        let mut opts: Vec<(String, Option<PathBuf>)> = model
            .folder_files
            .iter()
            .map(|f| {
                (
                    format!("{}  ({})", f.name, format_bytes(f.size_bytes)),
                    Some(f.path.clone()),
                )
            })
            .collect();
        opts.push((
            "None — standard split GGUF (no separate engram table)".to_string(),
            None,
        ));
        let preselect = model
            .config
            .engram_table_file
            .as_ref()
            .and_then(|p| opts.iter().position(|(_, opt)| opt.as_ref() == Some(p)))
            .unwrap_or(0);
        self.engram_options = opts;
        self.engram_list_state.select(Some(preselect));
        self.screen = Screen::EngramQuestion {
            model_id: model.id.clone(),
            start_after_save,
        };
    }

    fn save_engram_choice(
        &mut self,
        model_id: &str,
        engram_path: Option<PathBuf>,
    ) -> Option<SavedModelConfig> {
        let discovered = self.models.iter().find(|m| m.id == model_id)?.clone();
        let mut cfg = self.state.config.write();
        let mut model_cfg = discovered.config.clone();
        // Ensure primary model_file is NOT the selected engram table!
        if let Some(ref et) = engram_path {
            if model_cfg.model_file == *et {
                if let Some(other) = discovered.folder_files.iter().find(|f| f.path != *et) {
                    model_cfg.model_file.clone_from(&other.path);
                }
            }
        }
        model_cfg.engram_table_file = engram_path;
        model_cfg.ngram_storage = NgramStorageMode::Nvme;
        model_cfg.confirmed = true;

        cfg.models.insert(model_id.to_string(), model_cfg.clone());
        let _unused = cfg.save();
        drop(cfg);
        self.refresh_models();
        Some(model_cfg)
    }

    fn is_tts_mode(&self) -> bool {
        let cfg_engine = self.state.config.read().engine;
        cfg_engine.category() == EngineCategory::Tts
    }

    async fn speak_tts_input(&mut self) {
        let text = self.tts_input.trim().to_string();
        if text.is_empty() {
            self.tts_status = "Type something first, then press Enter to speak.".into();
            return;
        }
        let voice = self
            .tts_voices
            .get(self.tts_voice_idx)
            .cloned()
            .unwrap_or_else(|| "random".to_string());
        let temp = f64::from(self.tts_temp_tenths) / 10.0;
        let top_p = f64::from(self.tts_top_p_pct) / 100.0;
        let top_k = TTS_TOPK_STOPS
            .get(self.tts_top_k_idx)
            .copied()
            .unwrap_or(50);
        let ras_win_len = TTS_RAS_STOPS.get(self.tts_ras_idx).copied().unwrap_or(7);
        let scene_desc = TTS_SCENES
            .get(self.tts_scene_idx)
            .map_or("Audio is recorded from a quiet room.", |(_, d)| *d);

        let payload = serde_json::json!({
            "input": text,
            "voice": voice,
            "language": "en",
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "ras_win_len": ras_win_len,
            "scene_description": scene_desc,
            "stream": self.tts_stream,
        });

        self.tts_status = format!("Synthesizing with voice '{voice}'...");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let url = "http://127.0.0.1:8082/v1/audio/speech";
        match client.post(url).json(&payload).send().await {
            Ok(resp) if resp.status().is_success() => {
                let actual_voice = resp
                    .headers()
                    .get("x-higgs-voice")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or(&voice)
                    .to_string();
                let dur = resp
                    .headers()
                    .get("x-higgs-duration-sec")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("?")
                    .to_string();
                match resp.bytes().await {
                    Ok(bytes) => {
                        let out_path = PathBuf::from("/tmp/cobalt-last-tts.wav");
                        if std::fs::write(&out_path, &bytes).is_ok() {
                            // Try playing locally via aplay in background (non-fatal on headless boxes)
                            let _unused = std::process::Command::new("aplay")
                                .arg("-q")
                                .arg(&out_path)
                                .stdout(std::process::Stdio::null())
                                .stderr(std::process::Stdio::null())
                                .spawn();
                            self.tts_status = format!(
                                "✓ Spoke ({}s, voice={}) → {}",
                                dur,
                                actual_voice,
                                out_path.display()
                            );
                        } else {
                            self.tts_status = format!(
                                "✓ Generated {} bytes (voice={})",
                                bytes.len(),
                                actual_voice
                            );
                        }
                        self.tts_input.clear();
                    }
                    Err(e) => {
                        self.tts_status = format!("Audio read error: {e}");
                    }
                }
            }
            Ok(resp) => {
                let code = resp.status();
                let err_txt = resp.text().await.unwrap_or_default();
                self.tts_status = format!(
                    "TTS error {}: {}",
                    code,
                    err_txt.chars().take(60).collect::<String>()
                );
            }
            Err(e) => {
                self.tts_status = format!("TTS request failed (start TTS model first): {e}");
            }
        }
    }

    async fn launch_model(&mut self, model_cfg: SavedModelConfig) {
        let cfg = {
            let mut c = self.state.config.write();
            c.active_model = Some(model_cfg.id.clone());
            c.models.insert(model_cfg.id.clone(), model_cfg.clone());
            let _unused = c.save();
            c.clone()
        };
        match self.state.supervisor.start_model(&cfg, &model_cfg).await {
            Ok(()) => {
                self.status_banner = format!(
                    "Started {} ({}, ngram={})",
                    model_cfg.id,
                    model_cfg.engine.unwrap_or(cfg.engine).as_str(),
                    model_cfg.ngram_storage.as_str()
                );
            }
            Err(e) => {
                self.status_banner = format!("Launch error: {e}");
            }
        }
    }
}

pub(crate) async fn run_tui(state: Arc<AppState>, force_setup: bool) -> Result<()> {
    run_tui_with_session(state, force_setup, None).await
}

pub(crate) async fn run_tui_with_session(
    state: Arc<AppState>,
    force_setup: bool,
    initial_session: Option<SessionSnapshot>,
) -> Result<()> {
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let mut app = TuiApp::new(state, force_setup);
    if let Some(snap) = initial_session {
        app.apply_session(snap);
    }
    let res = run_event_loop(&mut terminal, &mut app).await;

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;
    res
}

#[expect(
    clippy::too_many_lines,
    reason = "Central TUI event and key dispatch loop across all screens and modals"
)]
async fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut TuiApp,
) -> Result<()> {
    loop {
        if app.last_metrics_tick.elapsed() >= Duration::from_secs(2) {
            app.metrics = sample_metrics();
            app.last_metrics_tick = Instant::now();
        }
        if let Some(dp) = app.state.downloads.progress() {
            if dp.status == "done" && dp.finished_model_id != app.dl_last_finished_id {
                app.dl_last_finished_id.clone_from(&dp.finished_model_id);
                app.refresh_models();
                let cfg = app.state.config.read().clone();
                app.dl_installed = crate::catalog::installed_map_for_catalog(&cfg, &app.dl_catalog);
                app.status_banner = dp.message;
            }
        }

        terminal.draw(|f| render(f, app))?;

        if event::poll(Duration::from_millis(120))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
                    if app.confirm_exit {
                        app.state.supervisor.stop().await;
                        break;
                    }
                    app.confirm_exit = true;
                    continue;
                }

                if app.confirm_exit {
                    app.confirm_exit = false;
                    continue;
                }

                match app.screen.clone() {
                    Screen::FirstTimeHardwareScan => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::SetupEngine;
                        }
                        KeyCode::Char('r') => {
                            app.hw = crate::hwdb::scan_and_save_hardware();
                            app.status_banner =
                                format!("Rescanned hardware: {}", app.hw.tier.display_name());
                        }
                        KeyCode::Enter => {
                            app.setup_cat_idx = 0;
                            app.setup_rec_idx = 0;
                            app.install_status.clear();
                            app.screen = Screen::SetupEngineCategory;
                        }
                        _ => {}
                    },
                    Screen::SetupEngineCategory => {
                        let cats = [
                            EngineCategory::Llm,
                            EngineCategory::Stt,
                            EngineCategory::Tts,
                            EngineCategory::Image,
                        ];
                        let cur_cat = cats[app.setup_cat_idx];
                        let cfg = app.state.config.read().clone();
                        let detected = detect_engines(&cfg);
                        let (installed_list, not_installed_list) =
                            split_setup_catalog(app.hw.tier, cur_cat, &detected);
                        let flat: Vec<_> = installed_list
                            .into_iter()
                            .chain(not_installed_list)
                            .collect();
                        match key.code {
                            KeyCode::Esc => {
                                app.engines = installed_engines_only(&cfg);
                                app.screen = Screen::SetupEngine;
                            }
                            KeyCode::Left => {
                                app.setup_cat_idx = if app.setup_cat_idx == 0 {
                                    2
                                } else {
                                    app.setup_cat_idx - 1
                                };
                                app.setup_rec_idx = 0;
                            }
                            KeyCode::Right | KeyCode::Tab => {
                                app.setup_cat_idx = (app.setup_cat_idx + 1) % 3;
                                app.setup_rec_idx = 0;
                            }
                            KeyCode::Up => {
                                app.setup_rec_idx = app.setup_rec_idx.saturating_sub(1);
                            }
                            KeyCode::Down => {
                                // Last slot (flat.len()) is the navigable red [ Uninstall Engine ] button.
                                if app.setup_rec_idx < flat.len() {
                                    app.setup_rec_idx += 1;
                                }
                            }
                            KeyCode::Char('u' | 'U') => {
                                app.uninstall_engines =
                                    crate::engines::list_uninstallable_engines(&cfg);
                                app.uninstall_idx = 0;
                                app.screen = Screen::SetupEngineUninstall;
                            }
                            KeyCode::Enter => {
                                if app.setup_rec_idx == flat.len() {
                                    app.uninstall_engines =
                                        crate::engines::list_uninstallable_engines(&cfg);
                                    app.uninstall_idx = 0;
                                    app.screen = Screen::SetupEngineUninstall;
                                } else if let Some(entry) = flat.get(app.setup_rec_idx) {
                                    let already = detected
                                        .iter()
                                        .any(|e| e.kind == entry.kind && e.installed);
                                    if already {
                                        app.install_status = format!(
                                            "{} is already installed! Press Esc to select it.",
                                            entry.kind.display_name()
                                        );
                                    } else {
                                        app.install_confirm_yes = true;
                                        app.screen = Screen::SetupEngineInstall {
                                            engine: entry.kind,
                                            size_gb: entry.size_gb,
                                        };
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    Screen::SetupEngineUninstall => match key.code {
                        KeyCode::Esc => {
                            let cfg = app.state.config.read().clone();
                            app.engines = installed_engines_only(&cfg);
                            app.screen = Screen::SetupEngineCategory;
                        }
                        KeyCode::Up => {
                            app.uninstall_idx = app.uninstall_idx.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            if app.uninstall_idx + 1 < app.uninstall_engines.len() {
                                app.uninstall_idx += 1;
                            }
                        }
                        KeyCode::Enter => {
                            if let Some(info) = app.uninstall_engines.get(app.uninstall_idx) {
                                if !info.paths.is_empty() {
                                    app.uninstall_confirm_yes = false;
                                    app.screen = Screen::SetupEngineUninstallConfirm {
                                        engine: info.kind,
                                        size_bytes: info.size_bytes,
                                    };
                                }
                            }
                        }
                        _ => {}
                    },
                    Screen::SetupEngineUninstallConfirm {
                        engine,
                        size_bytes: _,
                    } => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::SetupEngineUninstall;
                        }
                        KeyCode::Left | KeyCode::Right | KeyCode::Tab => {
                            app.uninstall_confirm_yes = !app.uninstall_confirm_yes;
                        }
                        KeyCode::Enter => {
                            if app.uninstall_confirm_yes {
                                let running_same = {
                                    let st = app.state.supervisor.state_for(engine.category());
                                    st.running && st.engine == engine
                                };
                                if running_same {
                                    app.state.supervisor.stop_category(engine.category()).await;
                                }
                                let cfg = app.state.config.read().clone();
                                match crate::engines::uninstall_engine(engine, &cfg) {
                                    Ok((cnt, freed)) => {
                                        let gb = u64_to_f64_display(freed) / 1_073_741_824.0;
                                        app.install_status = format!(
                                            "Uninstalled {} ({} item(s), freed {:.2} GB).",
                                            engine.display_name(),
                                            cnt,
                                            gb
                                        );
                                        app.engines = installed_engines_only(&cfg);
                                        app.uninstall_engines =
                                            crate::engines::list_uninstallable_engines(&cfg);
                                        if app.uninstall_idx >= app.uninstall_engines.len() {
                                            app.uninstall_idx =
                                                app.uninstall_engines.len().saturating_sub(1);
                                        }
                                    }
                                    Err(e) => {
                                        app.install_status = format!("Uninstall failed: {e}");
                                    }
                                }
                            }
                            app.screen = Screen::SetupEngineUninstall;
                        }
                        _ => {}
                    },
                    Screen::SetupEngineInstall { engine, size_gb: _ } => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::SetupEngineCategory;
                        }
                        KeyCode::Left | KeyCode::Right | KeyCode::Tab => {
                            app.install_confirm_yes = !app.install_confirm_yes;
                        }
                        KeyCode::Char('y' | 'Y') => {
                            app.install_confirm_yes = true;
                        }
                        KeyCode::Char('n' | 'N') => {
                            app.install_confirm_yes = false;
                        }
                        KeyCode::Enter => {
                            if app.install_confirm_yes {
                                let script = crate::engines::install_engine_script(engine);
                                app.install_status =
                                    format!("Installing {}...", engine.display_name());
                                let res = std::process::Command::new("bash")
                                    .arg("-lc")
                                    .arg(&script)
                                    .status();
                                let cfg = app.state.config.read().clone();
                                app.engines = installed_engines_only(&cfg);
                                match res {
                                    Ok(st) if st.success() => {
                                        app.install_status =
                                            format!("✓ Installed {}!", engine.display_name());
                                    }
                                    Ok(st) => {
                                        app.install_status = format!(
                                            "Installer exited with {} for {}",
                                            st,
                                            engine.as_str()
                                        );
                                    }
                                    Err(e) => {
                                        app.install_status = format!("Install failed: {e}");
                                    }
                                }
                            }
                            app.screen = Screen::SetupEngineCategory;
                        }
                        _ => {}
                    },
                    Screen::SetupEngine => match key.code {
                        KeyCode::Char('i' | 'I') => {
                            app.hw = crate::hwdb::load_or_scan_hardware();
                            app.screen = Screen::FirstTimeHardwareScan;
                        }
                        KeyCode::Esc | KeyCode::Char('q') => {
                            if app.state.config.read().setup_complete {
                                app.screen = Screen::Dashboard;
                            } else {
                                break;
                            }
                        }
                        KeyCode::Up => {
                            let i = app.home_cat_state.selected().unwrap_or(0);
                            app.home_cat_state.select(Some(i.saturating_sub(1)));
                        }
                        KeyCode::Down => {
                            let i = app.home_cat_state.selected().unwrap_or(0);
                            let next = (i + 1).min(HomeCategory::all().len().saturating_sub(1));
                            app.home_cat_state.select(Some(next));
                        }
                        KeyCode::Enter => {
                            let idx = app.home_cat_state.selected().unwrap_or(0);
                            let hc = HomeCategory::all()[idx.min(HomeCategory::all().len() - 1)];
                            let cfg_snap = app.state.config.read().clone();
                            let all_det = detect_engines(&cfg_snap);
                            let default_engine = match hc {
                                HomeCategory::Llm => {
                                    if all_det
                                        .iter()
                                        .any(|d| d.kind == EngineKind::Pxa && d.installed)
                                    {
                                        EngineKind::Pxa
                                    } else {
                                        all_det
                                            .iter()
                                            .find(|d| d.installed && d.kind.is_llm())
                                            .map_or(EngineKind::Pxa, |d| d.kind)
                                    }
                                }
                                HomeCategory::Tts => {
                                    if all_det
                                        .iter()
                                        .any(|d| d.kind == EngineKind::AudioCpp && d.installed)
                                    {
                                        EngineKind::AudioCpp
                                    } else {
                                        all_det
                                            .iter()
                                            .find(|d| {
                                                d.installed
                                                    && d.kind.category() == EngineCategory::Tts
                                            })
                                            .map_or(EngineKind::AudioCpp, |d| d.kind)
                                    }
                                }
                                HomeCategory::Stt => EngineKind::Whisper,
                                HomeCategory::ComfyUi => EngineKind::ComfyUi,
                                HomeCategory::Image => {
                                    if all_det
                                        .iter()
                                        .any(|d| d.kind == EngineKind::Forge && d.installed)
                                    {
                                        EngineKind::Forge
                                    } else if all_det
                                        .iter()
                                        .any(|d| d.kind == EngineKind::SdCpp && d.installed)
                                    {
                                        EngineKind::SdCpp
                                    } else {
                                        EngineKind::Forge
                                    }
                                }
                            };
                            {
                                let mut cfg = app.state.config.write();
                                cfg.engine = default_engine;
                                cfg.models_dir = default_models_dir_for_engine(default_engine);
                                cfg.setup_complete = true;
                                let _unused = cfg.ensure_models_dir();
                                let _unused = cfg.save();
                            }
                            app.state.supervisor.set_engine_for(default_engine);
                            app.active_home_category = hc;
                            app.selected_engine = default_engine;
                            app.refresh_models();
                            app.status_banner = format!(
                                "{} — {} model(s) found",
                                hc.display_name(),
                                app.models.len()
                            );
                            app.screen = Screen::Dashboard;
                        }
                        _ => {}
                    },

                    Screen::SetupModelsDir => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::SetupEngine;
                        }
                        KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                            app.models_dir_input.clear();
                        }
                        KeyCode::Backspace => {
                            app.models_dir_input.pop();
                        }
                        KeyCode::Char(c)
                            if !key.modifiers.contains(KeyModifiers::CONTROL)
                                && !key.modifiers.contains(KeyModifiers::ALT) =>
                        {
                            app.models_dir_input.push(c);
                        }
                        KeyCode::Enter => {
                            let dir = if app.models_dir_input.trim().is_empty() {
                                default_models_dir_for_engine(app.selected_engine)
                            } else {
                                expand_tilde(&app.models_dir_input)
                            };
                            {
                                let mut cfg = app.state.config.write();
                                cfg.engine = app.selected_engine;
                                cfg.models_dir.clone_from(&dir);
                                cfg.setup_complete = true;
                                let _unused = cfg.ensure_models_dir();
                                let _unused = cfg.save();
                            }
                            app.state.supervisor.set_engine_for(app.selected_engine);
                            app.refresh_models();
                            app.status_banner = format!(
                                "Saved engine={} models={} — select a model to set context & launch",
                                app.selected_engine.as_str(),
                                dir.display()
                            );
                            app.screen = Screen::Dashboard;
                        }
                        _ => {}
                    },

                    Screen::SelectContext { model_id } => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::Dashboard;
                        }
                        KeyCode::Up => {
                            app.context_modal_focus = 0;
                        }
                        KeyCode::Down => {
                            app.context_modal_focus = 1;
                        }
                        KeyCode::Tab | KeyCode::Char('k' | 'K') => {
                            app.setup_kv_cache = app.setup_kv_cache.next();
                        }
                        KeyCode::Left => {
                            if app.context_modal_focus == 0 {
                                app.setup_kv_cache = app.setup_kv_cache.prev();
                            } else {
                                app.setup_ctx_idx = app.setup_ctx_idx.saturating_sub(1);
                            }
                        }
                        KeyCode::Right => {
                            if app.context_modal_focus == 0 {
                                app.setup_kv_cache = app.setup_kv_cache.next();
                            } else {
                                app.setup_ctx_idx =
                                    (app.setup_ctx_idx + 1).min(CTX_STOPS.len().saturating_sub(1));
                            }
                        }
                        KeyCode::Home => {
                            if app.context_modal_focus == 0 {
                                app.setup_kv_cache = KvCacheType::Fp16;
                            } else {
                                app.setup_ctx_idx = 0;
                            }
                        }
                        KeyCode::End => {
                            if app.context_modal_focus == 0 {
                                app.setup_kv_cache = KvCacheType::Q4;
                            } else {
                                app.setup_ctx_idx = CTX_STOPS.len().saturating_sub(1);
                            }
                        }
                        KeyCode::Enter => {
                            let chosen_ctx = CTX_STOPS[app.setup_ctx_idx];
                            let chosen_kv = app.setup_kv_cache;
                            if let Some(m) = app.models.iter().find(|m| m.id == model_id).cloned() {
                                let est = estimate_context_memory_with_kv(
                                    chosen_ctx,
                                    Some(m.id.as_str()),
                                    Some(m.size_bytes),
                                    chosen_kv,
                                    &app.metrics,
                                );
                                let mut model_cfg = m.config.clone();
                                model_cfg.ctx_size = chosen_ctx;
                                model_cfg.kv_offload_ram = est.ram_offload_enabled;
                                model_cfg.kv_cache_type = Some(chosen_kv);
                                {
                                    let mut cfg = app.state.config.write();
                                    cfg.ctx_size = chosen_ctx;
                                    cfg.kv_offload_ram = est.ram_offload_enabled;
                                    cfg.target_vram_mib = Some(est.vram_total_est_mib);
                                    cfg.target_ram_offload_mib = est.ram_offload_mib;
                                    cfg.models.insert(model_id.clone(), model_cfg.clone());
                                    let _unused = cfg.save();
                                }
                                app.refresh_models();
                                app.screen = Screen::Dashboard;
                                app.launch_model(model_cfg).await;
                            } else {
                                app.screen = Screen::Dashboard;
                            }
                        }
                        _ => {}
                    },

                    Screen::EngramQuestion {
                        model_id,
                        start_after_save,
                    } => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::Dashboard;
                        }
                        KeyCode::Up => {
                            let i = app.engram_list_state.selected().unwrap_or(0);
                            app.engram_list_state.select(Some(i.saturating_sub(1)));
                        }
                        KeyCode::Down => {
                            let i = app.engram_list_state.selected().unwrap_or(0);
                            let next = (i + 1).min(app.engram_options.len().saturating_sub(1));
                            app.engram_list_state.select(Some(next));
                        }
                        KeyCode::Enter => {
                            let chosen = app
                                .engram_list_state
                                .selected()
                                .and_then(|i| app.engram_options.get(i))
                                .and_then(|(_, path)| path.clone());
                            if let Some(saved) = app.save_engram_choice(&model_id, chosen) {
                                app.status_banner = format!(
                                    "Saved engram config for {model_id} (NVMe/SSD direct enabled)"
                                );
                                app.screen = Screen::Dashboard;
                                if start_after_save {
                                    app.metrics = sample_metrics();
                                    app.setup_ctx_idx = ctx_stop_index(saved.ctx_size);
                                    app.setup_kv_cache = saved.kv_cache_type.unwrap_or_else(|| {
                                        KvCacheType::default_for_model(&saved.id)
                                    });
                                    app.context_modal_focus = 1;
                                    app.screen = Screen::SelectContext { model_id: saved.id };
                                }
                            } else {
                                app.screen = Screen::Dashboard;
                            }
                        }
                        _ => {}
                    },

                    Screen::ModelConfig { model_id } => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::Dashboard;
                        }
                        KeyCode::Up => {
                            app.config_cursor = app.config_cursor.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            app.config_cursor = (app.config_cursor + 1).min(2);
                        }
                        KeyCode::Left if app.config_cursor == 2 => {
                            if let Some(m) = app.models.iter().find(|m| m.id == model_id).cloned() {
                                let idx = ctx_stop_index(m.config.ctx_size).saturating_sub(1);
                                let new_ctx = CTX_STOPS[idx];
                                let est = estimate_context_memory(
                                    new_ctx,
                                    Some(m.id.as_str()),
                                    Some(m.size_bytes),
                                    &app.metrics,
                                );
                                let mut cfg = app.state.config.write();
                                let mut entry = m.config;
                                entry.ctx_size = new_ctx;
                                entry.kv_offload_ram = est.ram_offload_enabled;
                                cfg.models.insert(model_id.clone(), entry);
                                let _unused = cfg.save();
                                drop(cfg);
                                app.refresh_models();
                            }
                        }
                        KeyCode::Right if app.config_cursor == 2 => {
                            if let Some(m) = app.models.iter().find(|m| m.id == model_id).cloned() {
                                let idx = (ctx_stop_index(m.config.ctx_size) + 1)
                                    .min(CTX_STOPS.len().saturating_sub(1));
                                let new_ctx = CTX_STOPS[idx];
                                let est = estimate_context_memory(
                                    new_ctx,
                                    Some(m.id.as_str()),
                                    Some(m.size_bytes),
                                    &app.metrics,
                                );
                                let mut cfg = app.state.config.write();
                                let mut entry = m.config;
                                entry.ctx_size = new_ctx;
                                entry.kv_offload_ram = est.ram_offload_enabled;
                                cfg.models.insert(model_id.clone(), entry);
                                let _unused = cfg.save();
                                drop(cfg);
                                app.refresh_models();
                            }
                        }
                        KeyCode::Enter => {
                            if app.config_cursor == 0 {
                                // Change engram table selection
                                if let Some(m) =
                                    app.models.iter().find(|m| m.id == model_id).cloned()
                                {
                                    if m.folder_files.is_empty() {
                                        app.status_banner =
                                            "Single-file model has no folder engram table".into();
                                    } else {
                                        app.open_engram_question(&m, false);
                                    }
                                }
                            } else if app.config_cursor == 1 {
                                // Toggle NVMe/SSD vs RAM
                                let mut cfg = app.state.config.write();
                                if let Some(m) =
                                    app.models.iter().find(|m| m.id == model_id).cloned()
                                {
                                    let mut entry = m.config;
                                    entry.ngram_storage = match entry.ngram_storage {
                                        NgramStorageMode::Nvme => NgramStorageMode::Ram,
                                        NgramStorageMode::Ram => NgramStorageMode::Nvme,
                                    };
                                    entry.confirmed = true;
                                    cfg.models.insert(model_id.clone(), entry);
                                    let _unused = cfg.save();
                                }
                                drop(cfg);
                                app.refresh_models();
                            } else if app.config_cursor == 2 {
                                // Step to next context size snap point
                                if let Some(m) =
                                    app.models.iter().find(|m| m.id == model_id).cloned()
                                {
                                    let idx =
                                        (ctx_stop_index(m.config.ctx_size) + 1) % CTX_STOPS.len();
                                    let new_ctx = CTX_STOPS[idx];
                                    let est = estimate_context_memory(
                                        new_ctx,
                                        Some(m.id.as_str()),
                                        Some(m.size_bytes),
                                        &app.metrics,
                                    );
                                    let mut cfg = app.state.config.write();
                                    let mut entry = m.config;
                                    entry.ctx_size = new_ctx;
                                    entry.kv_offload_ram = est.ram_offload_enabled;
                                    cfg.models.insert(model_id.clone(), entry);
                                    let _unused = cfg.save();
                                    drop(cfg);
                                    app.refresh_models();
                                }
                            }
                        }
                        _ => {}
                    },

                    Screen::SelectAudioMemory { model_id } => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::Dashboard;
                        }
                        KeyCode::Up => {
                            app.audio_modal_focus = app.audio_modal_focus.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            app.audio_modal_focus = (app.audio_modal_focus + 1).min(2);
                        }
                        KeyCode::Char(' ') => {
                            if app.audio_modal_focus == 0 {
                                app.audio_cpu_only = !app.audio_cpu_only;
                            }
                        }
                        KeyCode::Left => match app.audio_modal_focus {
                            0 => app.audio_cpu_only = !app.audio_cpu_only,
                            1 if !app.audio_cpu_only => {
                                app.audio_vram_limit_mib =
                                    app.audio_vram_limit_mib.saturating_sub(512);
                            }
                            2 => {
                                app.audio_ram_limit_mib =
                                    app.audio_ram_limit_mib.saturating_sub(512);
                            }
                            _ => {}
                        },
                        KeyCode::Right => match app.audio_modal_focus {
                            0 => app.audio_cpu_only = !app.audio_cpu_only,
                            1 if !app.audio_cpu_only => {
                                let max_vram: u64 = app
                                    .metrics
                                    .gpus
                                    .iter()
                                    .map(|g| g.vram_total_mib)
                                    .sum::<u64>()
                                    .max(16_384);
                                app.audio_vram_limit_mib =
                                    (app.audio_vram_limit_mib + 512).min(max_vram);
                            }
                            2 => {
                                let max_ram = app.metrics.ram_total_mib.max(16_384);
                                app.audio_ram_limit_mib =
                                    (app.audio_ram_limit_mib + 512).min(max_ram);
                            }
                            _ => {}
                        },
                        KeyCode::Enter => {
                            if let Some(m) = app.models.iter().find(|m| m.id == model_id).cloned() {
                                let mut model_cfg = m.config.clone();
                                model_cfg.audio_cpu_only = app.audio_cpu_only;
                                model_cfg.audio_vram_limit_mib =
                                    if app.audio_cpu_only || app.audio_vram_limit_mib == 0 {
                                        None
                                    } else {
                                        Some(app.audio_vram_limit_mib)
                                    };
                                model_cfg.audio_ram_limit_mib = if app.audio_ram_limit_mib == 0 {
                                    None
                                } else {
                                    Some(app.audio_ram_limit_mib)
                                };
                                {
                                    let mut cfg = app.state.config.write();
                                    if let Some(eng) = model_cfg.engine {
                                        cfg.engine = eng;
                                    }
                                    cfg.models.insert(model_id.clone(), model_cfg.clone());
                                    let _unused = cfg.save();
                                }
                                app.refresh_models();
                                app.screen = Screen::Dashboard;
                                app.launch_model(model_cfg).await;
                            } else {
                                app.screen = Screen::Dashboard;
                            }
                        }
                        _ => {}
                    },

                    Screen::LaunchPopup { model_id } => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::Dashboard;
                        }
                        KeyCode::Up => {
                            app.launch_focus = app.launch_focus.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            app.launch_focus = (app.launch_focus + 1).min(3);
                        }
                        KeyCode::Left => {
                            if app.launch_focus == 0 && !app.launch_engine_options.is_empty() {
                                app.launch_engine_idx = app.launch_engine_idx.saturating_sub(1);
                            } else if matches!(app.launch_focus, 1 | 3) {
                                app.launch_focus = 2;
                            }
                        }
                        KeyCode::Right => {
                            if app.launch_focus == 0 && !app.launch_engine_options.is_empty() {
                                app.launch_engine_idx = (app.launch_engine_idx + 1)
                                    .min(app.launch_engine_options.len().saturating_sub(1));
                            } else if matches!(app.launch_focus, 1 | 2) {
                                app.launch_focus = 3;
                            }
                        }
                        KeyCode::Char('e' | 'E') => {
                            if !app.launch_engine_options.is_empty() {
                                app.launch_engine_idx =
                                    (app.launch_engine_idx + 1) % app.launch_engine_options.len();
                            }
                        }
                        KeyCode::Tab => {
                            app.launch_focus = (app.launch_focus + 1) % 4;
                        }
                        KeyCode::Enter => match app.launch_focus {
                            0 => {
                                if !app.launch_engine_options.is_empty() {
                                    app.launch_engine_idx = (app.launch_engine_idx + 1)
                                        % app.launch_engine_options.len();
                                }
                            }
                            1 => {
                                let cfg = app.state.config.read().clone();
                                app.lora_available = discover_lora_adapters(&cfg);
                                app.lora_cursor = 0;
                                app.screen = Screen::LoraPicker { model_id };
                            }
                            2 => {
                                app.screen = Screen::Dashboard;
                            }
                            _ => {
                                let chosen_engine = app
                                    .launch_engine_options
                                    .get(app.launch_engine_idx)
                                    .map(|o| o.engine);
                                // Persist selected engine & LoRA adapters on model config before launching
                                {
                                    let mut cfg = app.state.config.write();
                                    if let Some(m) = app.models.iter().find(|m| m.id == model_id) {
                                        let mut entry = cfg
                                            .models
                                            .get(&model_id)
                                            .cloned()
                                            .unwrap_or_else(|| m.config.clone());
                                        if let Some(eng) = chosen_engine {
                                            if entry.engine.is_some() && entry.engine != Some(eng) {
                                                entry.extra_args.clear();
                                            }
                                            entry.engine = Some(eng);
                                            cfg.engine = eng;
                                        }
                                        entry.lora_adapters.clone_from(&app.lora_selected);
                                        cfg.models.insert(model_id.clone(), entry);
                                        let _unused = cfg.save();
                                    }
                                }
                                if let Some(eng) = chosen_engine {
                                    app.selected_engine = eng;
                                    app.state.supervisor.set_engine_for(eng);
                                }
                                app.refresh_models();
                                if let Some(m) =
                                    app.models.iter().find(|m| m.id == model_id).cloned()
                                {
                                    let model_engine =
                                        m.config.engine.unwrap_or(app.state.config.read().engine);
                                    if !model_engine.is_llm() {
                                        app.screen = Screen::Dashboard;
                                        app.launch_model(m.config).await;
                                    } else if m.needs_engram_question {
                                        app.open_engram_question(&m, true);
                                    } else {
                                        app.metrics = sample_metrics();
                                        app.setup_ctx_idx = ctx_stop_index(m.config.ctx_size);
                                        app.setup_kv_cache =
                                            m.config.kv_cache_type.unwrap_or_else(|| {
                                                KvCacheType::default_for_model(&m.id)
                                            });
                                        app.context_modal_focus = 1;
                                        app.screen = Screen::SelectContext { model_id: m.id };
                                    }
                                } else {
                                    app.screen = Screen::Dashboard;
                                }
                            }
                        },
                        _ => {}
                    },
                    Screen::LoraPicker { model_id } => match key.code {
                        KeyCode::Esc | KeyCode::Char('b') => {
                            app.screen = Screen::LaunchPopup { model_id };
                        }
                        KeyCode::Up => {
                            app.lora_cursor = app.lora_cursor.saturating_sub(1);
                        }
                        KeyCode::Down => {
                            let max = app.lora_available.len(); // last row = Done
                            if app.lora_cursor < max {
                                app.lora_cursor += 1;
                            }
                        }
                        KeyCode::Char('r') => {
                            let cfg = app.state.config.read().clone();
                            app.lora_available = discover_lora_adapters(&cfg);
                            if app.lora_cursor > app.lora_available.len() {
                                app.lora_cursor = app.lora_available.len();
                            }
                            app.status_banner = format!(
                                "Rescanned lora-adapters ({} found)",
                                app.lora_available.len()
                            );
                        }
                        KeyCode::Char(' ') | KeyCode::Enter => {
                            if app.lora_cursor >= app.lora_available.len() {
                                app.screen = Screen::LaunchPopup { model_id };
                            } else if let Some(path) = app.lora_available.get(app.lora_cursor) {
                                if let Some(pos) = app.lora_selected.iter().position(|p| p == path)
                                {
                                    app.lora_selected.remove(pos);
                                } else {
                                    app.lora_selected.push(path.clone());
                                }
                            }
                        }
                        _ => {}
                    },
                    Screen::Dashboard => {
                        if app.is_tts_mode() && app.tts_panel_focused {
                            if app.tts_voice_picking {
                                match key.code {
                                    KeyCode::Esc => {
                                        app.tts_voice_picking = false;
                                    }
                                    KeyCode::Up => {
                                        app.tts_voice_cursor =
                                            app.tts_voice_cursor.saturating_sub(1);
                                    }
                                    KeyCode::Down => {
                                        if app.tts_voice_cursor + 1 < app.tts_voices.len() {
                                            app.tts_voice_cursor += 1;
                                        }
                                    }
                                    KeyCode::Enter | KeyCode::Char(' ') => {
                                        app.tts_voice_idx = app.tts_voice_cursor;
                                        app.tts_voice_picking = false;
                                        let vname = app
                                            .tts_voices
                                            .get(app.tts_voice_idx)
                                            .cloned()
                                            .unwrap_or_else(|| "random".into());
                                        app.tts_status = format!("Selected voice: {vname}");
                                    }
                                    _ => {}
                                }
                            } else {
                                match key.code {
                                    KeyCode::Esc | KeyCode::Tab => {
                                        app.tts_panel_focused = false;
                                    }
                                    KeyCode::Up => {
                                        app.tts_row = app.tts_row.saturating_sub(1);
                                    }
                                    KeyCode::Down => {
                                        app.tts_row = (app.tts_row + 1).min(7);
                                    }
                                    KeyCode::Left if app.tts_row > 0 => match app.tts_row {
                                        1 => {
                                            if !app.tts_voices.is_empty() {
                                                app.tts_voice_idx = if app.tts_voice_idx == 0 {
                                                    app.tts_voices.len() - 1
                                                } else {
                                                    app.tts_voice_idx - 1
                                                };
                                            }
                                        }
                                        2 => {
                                            app.tts_temp_tenths =
                                                app.tts_temp_tenths.saturating_sub(1).max(1);
                                        }
                                        3 => {
                                            app.tts_top_p_pct =
                                                app.tts_top_p_pct.saturating_sub(1).max(10);
                                        }
                                        4 => {
                                            app.tts_top_k_idx = app.tts_top_k_idx.saturating_sub(1);
                                        }
                                        5 => app.tts_ras_idx = app.tts_ras_idx.saturating_sub(1),
                                        6 => {
                                            app.tts_scene_idx = if app.tts_scene_idx == 0 {
                                                TTS_SCENES.len() - 1
                                            } else {
                                                app.tts_scene_idx - 1
                                            };
                                        }
                                        7 => app.tts_stream = !app.tts_stream,
                                        _ => {}
                                    },
                                    KeyCode::Right if app.tts_row > 0 => match app.tts_row {
                                        1 => {
                                            if !app.tts_voices.is_empty() {
                                                app.tts_voice_idx =
                                                    (app.tts_voice_idx + 1) % app.tts_voices.len();
                                            }
                                        }
                                        2 => {
                                            app.tts_temp_tenths = (app.tts_temp_tenths + 1).min(15);
                                        }
                                        3 => app.tts_top_p_pct = (app.tts_top_p_pct + 1).min(100),
                                        4 => {
                                            app.tts_top_k_idx = (app.tts_top_k_idx + 1)
                                                .min(TTS_TOPK_STOPS.len() - 1);
                                        }
                                        5 => {
                                            app.tts_ras_idx =
                                                (app.tts_ras_idx + 1).min(TTS_RAS_STOPS.len() - 1);
                                        }
                                        6 => {
                                            app.tts_scene_idx =
                                                (app.tts_scene_idx + 1) % TTS_SCENES.len();
                                        }
                                        7 => app.tts_stream = !app.tts_stream,
                                        _ => {}
                                    },
                                    KeyCode::Enter => match app.tts_row {
                                        0 => {
                                            app.speak_tts_input().await;
                                        }
                                        1 => {
                                            app.tts_voices = discover_tts_voices();
                                            app.tts_voice_cursor = app
                                                .tts_voice_idx
                                                .min(app.tts_voices.len().saturating_sub(1));
                                            app.tts_voice_picking = true;
                                        }
                                        6 => {
                                            app.tts_scene_idx =
                                                (app.tts_scene_idx + 1) % TTS_SCENES.len();
                                        }
                                        7 => app.tts_stream = !app.tts_stream,
                                        _ => {}
                                    },
                                    KeyCode::Backspace if app.tts_row == 0 => {
                                        app.tts_input.pop();
                                    }
                                    KeyCode::Char(c) if app.tts_row == 0 => {
                                        app.tts_input.push(c);
                                    }
                                    _ => {}
                                }
                            }
                        } else {
                            match key.code {
                                KeyCode::Char('q') => {
                                    app.state.supervisor.stop().await;
                                    break;
                                }
                                KeyCode::Right | KeyCode::Tab if app.is_tts_mode() => {
                                    app.tts_voices = discover_tts_voices();
                                    app.tts_panel_focused = true;
                                }
                                KeyCode::Up => {
                                    let i = app.model_list_state.selected().unwrap_or(0);
                                    app.model_list_state.select(Some(i.saturating_sub(1)));
                                }
                                KeyCode::Down => {
                                    let i = app.model_list_state.selected().unwrap_or(0);
                                    let next = (i + 1).min(app.models.len().saturating_sub(1));
                                    app.model_list_state.select(Some(next));
                                }
                                KeyCode::Char('r') => {
                                    app.refresh_models();
                                    app.tts_voices = discover_tts_voices();
                                    app.status_banner =
                                        format!("Rescanned models ({} found)", app.models.len());
                                }
                                KeyCode::Char('d') => {
                                    app.open_download_catalog();
                                }
                                KeyCode::Char('s') => {
                                    let cfg = app.state.config.read().clone();
                                    app.engines = installed_engines_only(&cfg);
                                    app.screen = Screen::SetupEngine;
                                }
                                KeyCode::Char('x') => {
                                    let cat = app.state.config.read().engine.category();
                                    app.state.supervisor.stop_category(cat).await;
                                    app.status_banner =
                                        format!("Stopped {} inference engine", cat.as_str());
                                }
                                KeyCode::Char('c') => {
                                    if let Some(m) = app
                                        .model_list_state
                                        .selected()
                                        .and_then(|i| app.models.get(i))
                                        .cloned()
                                    {
                                        app.config_cursor = 0;
                                        app.screen = Screen::ModelConfig { model_id: m.id };
                                    }
                                }
                                KeyCode::Enter => {
                                    if let Some(m) = app
                                        .model_list_state
                                        .selected()
                                        .and_then(|i| app.models.get(i))
                                        .cloned()
                                    {
                                        let cfg = app.state.config.read().clone();
                                        let model_engine = m.config.engine.unwrap_or(cfg.engine);
                                        let is_audio = matches!(
                                            app.active_home_category,
                                            HomeCategory::Tts | HomeCategory::Stt
                                        ) || matches!(
                                            model_engine.category(),
                                            EngineCategory::Tts | EngineCategory::Stt
                                        );
                                        let is_llm = app.active_home_category == HomeCategory::Llm
                                            || model_engine.is_llm();
                                        if is_audio {
                                            app.metrics = sample_metrics();
                                            app.audio_cpu_only = m.config.audio_cpu_only;
                                            app.audio_vram_limit_mib =
                                                m.config.audio_vram_limit_mib.unwrap_or(0);
                                            app.audio_ram_limit_mib =
                                                m.config.audio_ram_limit_mib.unwrap_or(0);
                                            app.audio_modal_focus = 0;
                                            app.screen =
                                                Screen::SelectAudioMemory { model_id: m.id };
                                        } else if is_llm {
                                            let all_det = detect_engines(&cfg);
                                            app.launch_engine_options =
                                                recommended_engines_for_model(
                                                    &app.hw,
                                                    &m.id,
                                                    &m.path,
                                                    m.size_bytes,
                                                    &all_det,
                                                );
                                            app.launch_engine_idx = 0;
                                            app.lora_available = discover_lora_adapters(&cfg);
                                            app.lora_selected.clone_from(&m.config.lora_adapters);
                                            app.launch_focus = 3; // Highlight green Run button by default
                                            app.screen = Screen::LaunchPopup { model_id: m.id };
                                        } else {
                                            app.launch_model(m.config).await;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    Screen::DownloadCatalog => {
                        let has_unc = app.dl_catalog.iter().any(|f| f.has_uncensored_variant);
                        let max_idx = if has_unc {
                            app.dl_catalog.len()
                        } else {
                            app.dl_catalog.len().saturating_sub(1)
                        };
                        match key.code {
                            KeyCode::Esc | KeyCode::Char('q') => {
                                app.screen = Screen::Dashboard;
                            }
                            KeyCode::Up => {
                                app.dl_family_idx = app.dl_family_idx.saturating_sub(1);
                            }
                            KeyCode::Down => {
                                app.dl_family_idx = (app.dl_family_idx + 1).min(max_idx);
                            }
                            KeyCode::Char('u' | ' ') if has_unc => {
                                app.dl_uncensored = !app.dl_uncensored;
                            }
                            KeyCode::Char('c') => {
                                if app.state.downloads.is_active() {
                                    app.state.downloads.cancel();
                                    app.status_banner = "Cancelling download...".into();
                                } else {
                                    app.state.downloads.clear_finished();
                                }
                            }
                            KeyCode::Enter => {
                                if has_unc && app.dl_family_idx == 0 {
                                    app.dl_uncensored = !app.dl_uncensored;
                                } else {
                                    let fam_pos = if has_unc {
                                        app.dl_family_idx.saturating_sub(1)
                                    } else {
                                        app.dl_family_idx
                                    };
                                    if let Some(fam) = app.dl_catalog.get(fam_pos) {
                                        let fid = fam.id.clone();
                                        app.open_download_quants(fid);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    Screen::DownloadQuants { family_id } => match key.code {
                        KeyCode::Esc => {
                            app.screen = Screen::DownloadCatalog;
                        }
                        KeyCode::Up => {
                            let i = app.dl_quant_state.selected().unwrap_or(0);
                            app.dl_quant_state.select(Some(i.saturating_sub(1)));
                        }
                        KeyCode::Down => {
                            let len = app
                                .dl_catalog
                                .iter()
                                .find(|f| f.id == family_id)
                                .map_or(0, |f| f.variant(app.dl_uncensored).quants.len());
                            if len > 0 {
                                let i = app.dl_quant_state.selected().unwrap_or(0);
                                app.dl_quant_state.select(Some((i + 1).min(len - 1)));
                            }
                        }
                        KeyCode::Left => {
                            let stops: Vec<u32> = vec![
                                4096, 8192, 16384, 32768, 65536, 131_072, 262_144, 524_288,
                                1_048_576,
                            ];
                            if let Some(pos) = stops.iter().rposition(|&s| s < app.dl_ctx_size) {
                                app.dl_ctx_size = stops[pos];
                            }
                        }
                        KeyCode::Right => {
                            let max_ctx = app
                                .dl_catalog
                                .iter()
                                .find(|f| f.id == family_id)
                                .map_or(1_048_576, |f| f.native_context);
                            let stops: Vec<u32> = vec![
                                4096, 8192, 16384, 32768, 65536, 131_072, 262_144, 524_288,
                                1_048_576,
                            ];
                            if let Some(&next) =
                                stops.iter().find(|&&s| s > app.dl_ctx_size && s <= max_ctx)
                            {
                                app.dl_ctx_size = next;
                            }
                        }
                        KeyCode::Char('k') => {
                            app.dl_kv_cache = app.dl_kv_cache.next();
                        }
                        KeyCode::Char('v') => {
                            app.dl_kv_offload_ram = !app.dl_kv_offload_ram;
                        }
                        KeyCode::Char('u') => {
                            app.dl_uncensored = !app.dl_uncensored;
                            if let Some(fam) = app.dl_catalog.iter().find(|f| f.id == family_id) {
                                let v = fam.variant(app.dl_uncensored);
                                let rec = v.quants.iter().position(|q| q.recommended).unwrap_or(0);
                                app.dl_quant_state.select(Some(rec));
                            }
                        }
                        KeyCode::Char('r') => {
                            app.status_banner =
                                format!("Refreshing {family_id} from Hugging Face...");
                            match app
                                .state
                                .downloads
                                .refresh_variant_from_hf(&family_id, app.dl_uncensored)
                                .await
                            {
                                Ok(cnt) => {
                                    let cfg = app.state.config.read().clone();
                                    app.dl_catalog = app.state.downloads.catalog();
                                    app.dl_installed = crate::catalog::installed_map_for_catalog(
                                        &cfg,
                                        &app.dl_catalog,
                                    );
                                    app.status_banner =
                                        format!("Refreshed {family_id} ({cnt} quants).");
                                }
                                Err(e) => {
                                    app.status_banner = format!("HF refresh error: {e}");
                                }
                            }
                        }
                        KeyCode::Char('c') => {
                            if app.state.downloads.is_active() {
                                app.state.downloads.cancel();
                                app.status_banner = "Cancelling download...".into();
                            } else {
                                app.state.downloads.clear_finished();
                            }
                        }
                        KeyCode::Enter => {
                            let qid_opt = app
                                .dl_catalog
                                .iter()
                                .find(|f| f.id == family_id)
                                .and_then(|f| {
                                    let v = f.variant(app.dl_uncensored);
                                    app.dl_quant_state
                                        .selected()
                                        .and_then(|i| v.quants.get(i))
                                        .map(|q| (q.quant_id.clone(), q.model_id.clone()))
                                });
                            if let Some((qid, mid)) = qid_opt {
                                let ikey = format!("{family_id}::{qid}");
                                if *app
                                    .dl_installed
                                    .get(&ikey)
                                    .or_else(|| app.dl_installed.get(&mid))
                                    .unwrap_or(&false)
                                {
                                    app.status_banner = format!("{mid} is already installed!");
                                } else {
                                    let cfg = app.state.config.read().clone();
                                    let state_ref = app.state.clone();
                                    match app.state.downloads.start_download(
                                        &cfg,
                                        &family_id,
                                        app.dl_uncensored,
                                        &qid,
                                        app.dl_ctx_size,
                                        app.dl_kv_cache,
                                        app.dl_kv_offload_ram,
                                        move |saved| {
                                            {
                                                let mut c = state_ref.config.write();
                                                c.models.insert(saved.id.clone(), saved.clone());
                                                let _unused = c.save();
                                            }
                                            state_ref.supervisor.push_log(format!(
                                                "[cobalt-server] Downloaded {} (ngram_storage={}, loras={})",
                                                saved.id,
                                                saved.ngram_storage.as_str(),
                                                saved.lora_adapters.len()
                                            ));
                                        },
                                    ) {
                                        Ok(()) => {
                                            app.status_banner = format!("Downloading {mid}...");
                                        }
                                        Err(e) => {
                                            app.status_banner = format!("Download error: {e}");
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    },
                }
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_lines,
    reason = "Top-level TUI frame layout and screen dispatcher"
)]
fn render(frame: &mut Frame<'_>, app: &mut TuiApp) {
    let area = frame.area();
    frame.render_widget(
        Block::default().style(Style::default().bg(COLOR_BG).fg(COLOR_TEXT)),
        area,
    );

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(7),
            Constraint::Min(10),
            Constraint::Length(4),
        ])
        .split(area);

    render_header(frame, chunks[0], app);

    match app.screen.clone() {
        Screen::FirstTimeHardwareScan => render_first_time_hw_scan(frame, chunks[1], app),
        Screen::SetupEngineCategory => render_setup_engine_category(frame, chunks[1], app),
        Screen::SetupEngineInstall { engine, size_gb } => {
            render_setup_engine_category(frame, chunks[1], app);
            render_setup_engine_install_modal(frame, area, app, engine, size_gb);
        }
        Screen::SetupEngineUninstall => {
            render_setup_engine_category(frame, chunks[1], app);
            render_setup_engine_uninstall_modal(frame, area, app);
        }
        Screen::SetupEngineUninstallConfirm { engine, size_bytes } => {
            render_setup_engine_category(frame, chunks[1], app);
            render_setup_engine_uninstall_modal(frame, area, app);
            render_setup_engine_uninstall_confirm_modal(frame, area, app, engine, size_bytes);
        }
        Screen::SetupEngine => render_setup_engine(frame, chunks[1], app),
        Screen::SetupModelsDir => render_setup_models_dir(frame, chunks[1], app),
        Screen::Dashboard => render_dashboard(frame, chunks[1], app),
        Screen::LaunchPopup { model_id } => {
            render_dashboard(frame, chunks[1], app);
            render_launch_popup_modal(frame, area, app, &model_id);
        }
        Screen::LoraPicker { model_id } => {
            render_lora_picker(frame, chunks[1], app, &model_id);
        }
        Screen::SelectContext { model_id } => {
            render_dashboard(frame, chunks[1], app);
            render_select_context_modal(frame, area, app, &model_id);
        }
        Screen::SelectAudioMemory { model_id } => {
            render_dashboard(frame, chunks[1], app);
            render_select_audio_memory_modal(frame, area, app, &model_id);
        }
        Screen::EngramQuestion { model_id, .. } => {
            render_dashboard(frame, chunks[1], app);
            render_engram_modal(frame, area, app, &model_id);
        }
        Screen::ModelConfig { model_id } => {
            render_dashboard(frame, chunks[1], app);
            render_model_config_modal(frame, area, app, &model_id);
        }
        Screen::DownloadCatalog => {
            render_download_catalog(frame, chunks[1], app);
        }
        Screen::DownloadQuants { family_id } => {
            render_download_quants(frame, chunks[1], app, &family_id);
        }
    }

    let running_count = app.state.supervisor.running_count();
    let backend_running = running_count > 0;
    let mini_step = if backend_running {
        let ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis());
        ((ms / 150) % 3) as usize
    } else {
        0
    };
    let mini_grid = build_mini_svg_grid(mini_step);
    let state_span = if backend_running {
        Span::styled(
            format!("RUNNING ({running_count}/3)"),
            Style::default()
                .fg(COLOR_SUCCESS)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled("IDLE", Style::default().fg(COLOR_TEXT_MUTED))
    };

    let mut row0 = vec![Span::raw(" ")];
    row0.extend(mini_svg_row_spans(&mini_grid, 0));
    row0.push(Span::raw("  "));
    row0.push(Span::styled(
        "Engine: ",
        Style::default().fg(COLOR_TEXT_MUTED),
    ));
    row0.push(state_span);

    let mut row1 = vec![Span::raw(" ")];
    row1.extend(mini_svg_row_spans(&mini_grid, 1));
    row1.push(Span::raw("  "));
    row1.push(Span::styled(
        "Status: ",
        Style::default()
            .fg(COLOR_PRIMARY)
            .add_modifier(Modifier::BOLD),
    ));
    row1.push(Span::styled(
        app.status_banner.clone(),
        Style::default().fg(COLOR_TEXT),
    ));

    let mut row2 = vec![Span::raw(" ")];
    row2.extend(mini_svg_row_spans(&mini_grid, 2));

    let footer = Paragraph::new(vec![Line::from(row0), Line::from(row1), Line::from(row2)])
        .style(Style::default().bg(COLOR_BG))
        .block(
            Block::default()
                .borders(Borders::TOP)
                .border_style(Style::default().fg(COLOR_BORDER)),
        );
    frame.render_widget(footer, chunks[2]);

    if app.confirm_exit {
        render_exit_confirm_modal(frame, area);
    }
}

fn render_header(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let cfg = app.state.config.read().clone();
    let active_slots: Vec<String> = EngineCategory::all()
        .into_iter()
        .filter_map(|cat| {
            let st = app.state.supervisor.state_for(cat);
            if st.running {
                let port = if cat == EngineCategory::Llm {
                    cfg.port
                } else {
                    cat.default_port()
                };
                Some(format!(
                    "{}:{} {}",
                    cat.as_str(),
                    port,
                    st.model_id.as_deref().unwrap_or("-")
                ))
            } else {
                None
            }
        })
        .collect();

    let word_style = Style::default()
        .fg(COBALT_WORD_COLOR)
        .add_modifier(Modifier::BOLD);
    // Keep header logo still; the bottom-left mini logo rotates when an AI is running
    let grid = build_svg_grid(0);

    let mut lines: Vec<Line<'_>> = (0..5)
        .map(|row| {
            let mut spans = svg_row_spans(&grid, row);
            spans.push(Span::raw("  "));
            spans.push(Span::styled(WORDMARK_ART[row], word_style));
            Line::from(spans)
        })
        .collect();

    let status_line = if active_slots.is_empty() {
        Line::from(vec![
            Span::styled(
                "Cobalt 0.1 • Server  •  ",
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
            Span::styled(
                "IDLE",
                Style::default()
                    .fg(COLOR_WARNING)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "  http://{}.local:{}  |  Engine: {} {}  |  Models: {}",
                    app.hostname,
                    if cfg.engine.is_llm() {
                        cfg.port
                    } else {
                        cfg.engine.default_port()
                    },
                    cfg.engine.as_str().to_uppercase(),
                    cfg.engine.category().badge(),
                    cfg.models_dir.display()
                ),
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled(
                "Cobalt 0.1 • Server  •  ",
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
            Span::styled(
                format!("ONLINE ({}/3)", active_slots.len()),
                Style::default()
                    .fg(COLOR_SUCCESS)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "  {}  |  View: {}",
                    active_slots.join("  |  "),
                    cfg.engine.display_name()
                ),
                Style::default().fg(COLOR_TEXT),
            ),
        ])
    };
    lines.push(status_line);

    let p = Paragraph::new(lines)
        .alignment(Alignment::Center)
        .style(Style::default().bg(COLOR_BG))
        .block(
            Block::default()
                .borders(Borders::BOTTOM)
                .border_style(Style::default().fg(COLOR_BORDER)),
        );
    frame.render_widget(p, area);
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui engine-selection screen renderer"
)]
fn render_setup_engine(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let block = Block::default()
        .title(Span::styled(
            " Home — Choose a Category ",
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_PRIMARY))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(5),
            Constraint::Length(2),
        ])
        .split(inner);

    let intro = Paragraph::new(vec![
        Line::from(Span::styled(
            "Choose a category — LLMs pick model first, then recommended engine:",
            Style::default().fg(COLOR_TEXT),
        )),
        Line::from(Span::styled(
            "(ComfyUI is its own category for quick access alongside LLMs, TTS, STT, and Image Gen.)",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
    ]);
    frame.render_widget(intro, chunks[0]);

    let cfg = app.state.config.read().clone();
    let cats = HomeCategory::all();
    let items: Vec<ListItem<'_>> = cats
        .iter()
        .map(|&hc| {
            let slot_cat = hc.engine_category();
            let slot = app.state.supervisor.state_for(slot_cat);
            let running = slot.running
                && match hc {
                    HomeCategory::ComfyUi => slot.engine == EngineKind::ComfyUi,
                    HomeCategory::Image => slot.engine != EngineKind::ComfyUi,
                    _ => true,
                };
            let count = discover_models_for_home_category(&cfg, hc).len();
            let cat_color = match hc {
                HomeCategory::Llm => COLOR_PRIMARY,
                HomeCategory::Tts => Color::Magenta,
                HomeCategory::Stt => COLOR_WARNING,
                HomeCategory::ComfyUi | HomeCategory::Image => Color::Yellow,
            };
            let status_span = if running {
                Span::styled(
                    format!(
                        "● RUNNING ({})  ",
                        slot.model_id.as_deref().unwrap_or("active")
                    ),
                    Style::default()
                        .fg(COLOR_SUCCESS)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                Span::styled(
                    format!("{count} model{}  ", if count == 1 { "" } else { "s" }),
                    Style::default().fg(COLOR_TEXT_MUTED),
                )
            };
            ListItem::new(Line::from(vec![
                Span::styled(
                    format!("{:<18}", format!("{} :{}", hc.display_name(), hc.port())),
                    Style::default().fg(cat_color).add_modifier(Modifier::BOLD),
                ),
                Span::raw("  "),
                status_span,
                Span::styled(
                    format!("— {}", hc.subtitle()),
                    Style::default().fg(COLOR_TEXT_MUTED),
                ),
            ]))
        })
        .collect();

    let mut render_state = app.home_cat_state.clone();
    let list = List::new(items).highlight_symbol("▶ ").highlight_style(
        Style::default()
            .fg(COLOR_PRIMARY)
            .add_modifier(Modifier::BOLD),
    );
    frame.render_stateful_widget(list, chunks[1], &mut render_state);

    let hints = Paragraph::new(
        "[↑/↓] Choose Category   [Enter] Open   [i] Hardware & Install Engines   [Esc/q] Cancel",
    )
    .style(Style::default().fg(COLOR_TEXT_MUTED));
    frame.render_widget(hints, chunks[2]);
}

fn render_first_time_hw_scan(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let block = Block::default()
        .title(Span::styled(
            " First-Time Setup — Hardware Scan (SQLite) ",
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_PRIMARY))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let hw = &app.hw;
    let gpu_line = hw.gpu_summary_line();

    let rules_note: String = match hw.tier {
        crate::hwdb::HardwareTier::PascalP100 => {
            "Auto-rules: Tesla P100 (sm_60) → recommends PXA & Scream-P100 · Inkling 2 Mini → 1 GPU · Qwen4 → 2× P100 MoE tuning".into()
        }
        crate::hwdb::HardwareTier::PascalSm61 => {
            "Auto-rules: Pascal sm_61 (P40 / GTX 10-series / Titan Xp / Quadro P-series) → recommends PXA".into()
        }
        crate::hwdb::HardwareTier::VoltaSm70 => {
            "Auto-rules: Volta sm_70 (Tesla V100 / Quadro GV100) → recommends PXA".into()
        }
        crate::hwdb::HardwareTier::NvidiaLowVram => {
            "Auto-rules: NVIDIA ≤8 GB VRAM → recommends ik_llama.cpp (CUDA + CPU hybrid)".into()
        }
        crate::hwdb::HardwareTier::AmdRocm => {
            "Auto-rules: Modern AMD (RDNA 3/4 · RX 7000/9000 · Strix Halo) → recommends llama.cpp-rocm (default) & llama.cpp-vulkan".into()
        }
        crate::hwdb::HardwareTier::AmdVulkan => {
            "Auto-rules: AMD Polaris / Vega / RDNA 1 → recommends llama.cpp-vulkan".into()
        }
        crate::hwdb::HardwareTier::IntelGpu => {
            "Auto-rules: Intel Arc GPU → recommends llama.cpp-vulkan".into()
        }
        crate::hwdb::HardwareTier::AppleSilicon => {
            "Auto-rules: Apple Silicon → recommends MLX".into()
        }
        crate::hwdb::HardwareTier::CpuRamBound => {
            "Auto-rules: CPU / integrated graphics → recommends ik_llama.cpp with physical-core threading".into()
        }
        _ if hw.max_single_gpu_vram_mib > 12_288 => {
            "Auto-rules: >12 GiB VRAM per GPU → small models stream off 1 GPU by default".into()
        }
        _ => "Auto-rules: Tensor Core GPU detected → full GPU offload enabled".into(),
    };

    let lines = vec![
        Line::from(vec![
            Span::styled("Detected Tier:  ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(
                hw.tier.display_name(),
                Style::default()
                    .fg(COLOR_SUCCESS)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(Span::styled(
            format!("                {}", hw.tier.summary_blurb()),
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled("OS / Arch:      ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(format!("{} / {}", hw.os, hw.arch), Style::default().fg(COLOR_TEXT)),
        ]),
        Line::from(vec![
            Span::styled("CPU:            ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(
                format!(
                    "{} ({} phys / {} log cores · AVX2={} NEON={})",
                    hw.cpu_model, hw.physical_cores, hw.logical_cores, hw.has_avx2, hw.has_neon
                ),
                Style::default().fg(COLOR_TEXT),
            ),
        ]),
        Line::from(vec![
            Span::styled("System RAM:     ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(
                format!(
                    "{:.1} GiB ({} MiB)",
                    u64_to_f64_display(hw.ram_total_mib) / 1024.0,
                    hw.ram_total_mib
                ),
                Style::default().fg(COLOR_TEXT),
            ),
        ]),
        Line::from(vec![
            Span::styled("GPUs:           ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(gpu_line, Style::default().fg(COLOR_PRIMARY)),
        ]),
        Line::from(""),
        Line::from(Span::styled(rules_note, Style::default().fg(COLOR_WARNING))),
        Line::from(""),
        Line::from(Span::styled(
            "[Enter] Setup Inference Engines   [r] Rescan Hardware   [Esc] Skip to Installed Engines",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
    ];

    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn split_setup_catalog(
    tier: crate::hwdb::HardwareTier,
    category: EngineCategory,
    detected: &[DetectedEngine],
) -> (
    Vec<crate::hwdb::CatalogEngineEntry>,
    Vec<crate::hwdb::CatalogEngineEntry>,
) {
    let mut installed = Vec::new();
    let mut not_installed = Vec::new();
    for entry in tier.catalog_engines(category) {
        if detected.iter().any(|d| d.kind == entry.kind && d.installed) {
            installed.push(entry);
        } else {
            not_installed.push(entry);
        }
    }
    (installed, not_installed)
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui engine-category setup screen renderer"
)]
fn render_setup_engine_category(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let block = Block::default()
        .title(Span::styled(
            " Setup Inference Engines — Pick Category & Install ",
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_PRIMARY))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let cats = [
        (EngineCategory::Llm, "LLM (:8080)"),
        (EngineCategory::Stt, "STT (:8081)"),
        (EngineCategory::Tts, "TTS (:8082)"),
        (EngineCategory::Image, "Image Generation (:8083)"),
    ];
    let mut tab_spans = vec![Span::styled(
        "Category:  ",
        Style::default().fg(COLOR_TEXT_MUTED),
    )];
    for (idx, (_c, lbl)) in cats.iter().enumerate() {
        let sel = idx == app.setup_cat_idx;
        let style = if sel {
            Style::default()
                .fg(Color::Black)
                .bg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(COLOR_TEXT_MUTED)
        };
        tab_spans.push(Span::styled(format!(" [ {lbl} ] "), style));
        tab_spans.push(Span::raw("  "));
    }

    let cur_cat = cats[app.setup_cat_idx].0;
    let cfg = app.state.config.read().clone();
    let detected = detect_engines(&cfg);
    let (installed_list, not_installed_list) = split_setup_catalog(app.hw.tier, cur_cat, &detected);

    let mut lines = vec![
        Line::from(tab_spans),
        Line::from(Span::styled(
            format!("Hardware Tier: {}", app.hw.tier.display_name()),
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "INSTALLED ENGINES",
            Style::default()
                .fg(COLOR_SUCCESS)
                .add_modifier(Modifier::BOLD),
        )),
    ];

    let push_entry = |lines: &mut Vec<Line<'static>>,
                      idx: usize,
                      entry: &crate::hwdb::CatalogEngineEntry,
                      is_inst: bool| {
        let is_cur = idx == app.setup_rec_idx;
        let status_span = if is_inst {
            Span::styled(
                "[INSTALLED] ",
                Style::default()
                    .fg(COLOR_SUCCESS)
                    .add_modifier(Modifier::BOLD),
            )
        } else {
            Span::styled(
                format!("[~{:.1} GB]    ", entry.size_gb),
                Style::default().fg(COLOR_WARNING),
            )
        };
        let mut spans = vec![
            Span::styled(
                if is_cur { "▶ " } else { "  " },
                Style::default()
                    .fg(COLOR_PRIMARY)
                    .add_modifier(Modifier::BOLD),
            ),
            status_span,
        ];
        if entry.recommended {
            spans.push(Span::styled(
                "★ ",
                Style::default()
                    .fg(COLOR_PRIMARY)
                    .add_modifier(Modifier::BOLD),
            ));
        }
        spans.push(Span::styled(
            entry.kind.display_name(),
            Style::default()
                .fg(if is_cur { COLOR_PRIMARY } else { COLOR_TEXT })
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::styled(
            format!("  — {}", entry.reason),
            Style::default().fg(COLOR_TEXT_MUTED),
        ));
        lines.push(Line::from(spans));
    };

    if installed_list.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (None installed yet for this category)",
            Style::default().fg(COLOR_TEXT_MUTED),
        )));
    } else {
        for (idx, entry) in installed_list.iter().enumerate() {
            push_entry(&mut lines, idx, entry, true);
        }
    }

    lines.push(Line::from(""));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "────────────────────────────────────────────────────────────────",
        Style::default().fg(COLOR_TEXT_MUTED),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "NOT INSTALLED — SUPPORTED BY COBALT SERVER (★ = Recommended)",
        Style::default()
            .fg(COLOR_WARNING)
            .add_modifier(Modifier::BOLD),
    )));

    let offset = installed_list.len();
    if not_installed_list.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (All supported engines in this category are installed)",
            Style::default().fg(COLOR_TEXT_MUTED),
        )));
    } else {
        for (i, entry) in not_installed_list.iter().enumerate() {
            push_entry(&mut lines, offset + i, entry, false);
        }
    }

    let uninstall_slot = installed_list.len() + not_installed_list.len();
    let uninstall_focused = app.setup_rec_idx == uninstall_slot;
    let uninstall_btn_style = if uninstall_focused {
        Style::default()
            .fg(Color::Black)
            .bg(COLOR_DANGER)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default()
            .fg(COLOR_DANGER)
            .add_modifier(Modifier::BOLD)
    };
    lines.push(Line::from(""));
    lines.push(Line::from(vec![
        Span::styled(
            if uninstall_focused { "▶ " } else { "  " },
            Style::default()
                .fg(COLOR_DANGER)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("[ Uninstall Engine ]", uninstall_btn_style),
        Span::styled(
            "   (view installed engine sizes & delete — keeps your models)",
            Style::default().fg(COLOR_TEXT_MUTED),
        ),
    ]));

    lines.push(Line::from(""));
    if !app.install_status.is_empty() {
        lines.push(Line::from(Span::styled(
            app.install_status.clone(),
            Style::default()
                .fg(COLOR_SUCCESS)
                .add_modifier(Modifier::BOLD),
        )));
    }
    lines.push(Line::from(Span::styled(
        "[←/→] Switch LLM / STT / TTS   [↑/↓] Pick Engine / Uninstall   [Enter] Open   [u] Uninstall   [Esc] Done",
        Style::default().fg(COLOR_TEXT_MUTED),
    )));

    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_setup_engine_uninstall_modal(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let total_gb: f64 = app
        .uninstall_engines
        .iter()
        .map(|e| u64_to_f64_display(e.size_bytes))
        .sum::<f64>()
        / 1_073_741_824.0;
    let popup_h = u16::try_from(app.uninstall_engines.len())
        .unwrap_or(u16::MAX)
        .saturating_add(8)
        .clamp(11, 24);
    let popup = centered_rect(82, popup_h, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            format!(" Uninstall Engine — Total: {total_gb:.2} GB "),
            Style::default()
                .fg(COLOR_DANGER)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_DANGER))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let mut lines = vec![
        Line::from(Span::styled(
            "Removes only engine directories & ~/.local/bin symlinks. Your models are NOT deleted.",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
    ];
    if app.uninstall_engines.is_empty() {
        lines.push(Line::from(Span::styled(
            "  (No installed engines found.)",
            Style::default().fg(COLOR_TEXT_MUTED),
        )));
    } else {
        for (i, info) in app.uninstall_engines.iter().enumerate() {
            let is_cur = i == app.uninstall_idx;
            let gb = u64_to_f64_display(info.size_bytes) / 1_073_741_824.0;
            let size_lbl = if info.paths.is_empty() {
                "  external ".to_string()
            } else {
                format!("{gb:6.2} GB  ")
            };
            let cat_color = match info.category_key.as_str() {
                "llm" => COLOR_PRIMARY,
                "stt" => COLOR_WARNING,
                _ => Color::Magenta,
            };
            lines.push(Line::from(vec![
                Span::styled(
                    if is_cur { "▶ " } else { "  " },
                    Style::default()
                        .fg(COLOR_DANGER)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    size_lbl,
                    Style::default()
                        .fg(COLOR_WARNING)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{} ", info.category),
                    Style::default().fg(cat_color).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    info.display_name.clone(),
                    Style::default()
                        .fg(if is_cur { COLOR_DANGER } else { COLOR_TEXT })
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
        }
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "[↑/↓] Select Engine   [Enter] Delete Selected   [Esc] Back",
        Style::default().fg(COLOR_TEXT_MUTED),
    )));
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_setup_engine_uninstall_confirm_modal(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &TuiApp,
    engine: EngineKind,
    size_bytes: u64,
) {
    let gb = u64_to_f64_display(size_bytes) / 1_073_741_824.0;
    let popup = centered_rect(64, 10, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            " Confirm Uninstall ",
            Style::default()
                .fg(COLOR_DANGER)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_DANGER))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let yes_style = if app.uninstall_confirm_yes {
        Style::default()
            .fg(Color::Black)
            .bg(COLOR_DANGER)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(COLOR_TEXT_MUTED)
    };
    let no_style = if app.uninstall_confirm_yes {
        Style::default().fg(COLOR_TEXT_MUTED)
    } else {
        Style::default()
            .fg(Color::Black)
            .bg(COLOR_PRIMARY)
            .add_modifier(Modifier::BOLD)
    };
    let lines = vec![
        Line::from(vec![
            Span::raw("Delete "),
            Span::styled(
                engine.display_name(),
                Style::default()
                    .fg(COLOR_DANGER)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(" ({gb:.2} GB)?")),
        ]),
        Line::from(Span::styled(
            "Your downloaded models will NOT be deleted.",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
        Line::from(vec![
            Span::raw("          "),
            Span::styled(" [ Yes, Delete ] ", yes_style),
            Span::raw("      "),
            Span::styled(" [ Cancel ] ", no_style),
        ]),
    ];
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_setup_engine_install_modal(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &TuiApp,
    engine: EngineKind,
    size_gb: f32,
) {
    let popup = centered_rect(68, 11, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            " Install Inference Engine ",
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_PRIMARY))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let yes_style = if app.install_confirm_yes {
        Style::default()
            .fg(Color::Black)
            .bg(COLOR_SUCCESS)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(COLOR_TEXT_MUTED)
    };
    let no_style = if app.install_confirm_yes {
        Style::default().fg(COLOR_TEXT_MUTED)
    } else {
        Style::default()
            .fg(Color::Black)
            .bg(COLOR_DANGER)
            .add_modifier(Modifier::BOLD)
    };

    let lines = vec![
        Line::from(vec![
            Span::styled("Do you want to install ", Style::default().fg(COLOR_TEXT)),
            Span::styled(
                engine.display_name(),
                Style::default()
                    .fg(COLOR_PRIMARY)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled("?", Style::default().fg(COLOR_TEXT)),
        ]),
        Line::from(""),
        Line::from(vec![
            Span::styled(
                "Estimated installed size: ",
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
            Span::styled(
                format!("~{size_gb:.1} GB"),
                Style::default()
                    .fg(COLOR_WARNING)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(""),
        Line::from(vec![
            Span::raw("          "),
            Span::styled("  [ Yes — Install ]  ", yes_style),
            Span::raw("     "),
            Span::styled("  [ No — Cancel ]  ", no_style),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "[←/→] Toggle Yes/No   [Enter] Confirm   [Esc] Back",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
    ];

    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_setup_models_dir(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let block = Block::default()
        .title(Span::styled(
            " Step 2 / 2 — Models Folder Location ",
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_PRIMARY))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let default_dir = default_models_dir_for_engine(app.selected_engine);
    let lines = vec![
        Line::from(vec![
            Span::styled("Selected Engine: ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(
                format!(
                    "{}  {}",
                    app.selected_engine.display_name(),
                    app.selected_engine.category().badge()
                ),
                Style::default().fg(COLOR_TEXT).add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(""),
        Line::from(Span::styled(
            format!("Models Folder (default: {}):", default_dir.display()),
            Style::default().fg(COLOR_TEXT),
        )),
        Line::from(Span::styled(
            format!("> {}▏", app.models_dir_input),
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "• Subfolders inside the models directory are auto-detected as ngram/engram models.",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(Span::styled(
            "• Ngram embeddings run off NVMe/SSD by default (NOT RAM).",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "[Enter] Save & Open Dashboard   [Ctrl+U] Clear   [Esc] Back",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
    ];
    let p = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(p, inner);
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui context-window and memory modal renderer"
)]
fn render_select_context_modal(frame: &mut Frame<'_>, area: Rect, app: &TuiApp, model_id: &str) {
    let popup = centered_rect(78, 21, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            format!(" Context Window & Memory — {model_id} "),
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_PRIMARY))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let ctx_size = CTX_STOPS[app.setup_ctx_idx];
    let ref_model = app.models.iter().find(|m| m.id == model_id);
    let est = estimate_context_memory_with_kv(
        ctx_size,
        Some(model_id),
        ref_model.map(|m| m.size_bytes),
        app.setup_kv_cache,
        &app.metrics,
    );
    let slider_width = (inner.width.saturating_sub(8) as usize).clamp(24, 56);

    let kv_focused = app.context_modal_focus == 0;
    let ctx_focused = app.context_modal_focus == 1;

    let mut kv_spans: Vec<Span<'static>> = vec![Span::styled(
        if kv_focused {
            "▶ KV Cache:       "
        } else {
            "  KV Cache:       "
        },
        Style::default()
            .fg(if kv_focused {
                COLOR_PRIMARY
            } else {
                COLOR_TEXT_MUTED
            })
            .add_modifier(if kv_focused {
                Modifier::BOLD
            } else {
                Modifier::empty()
            }),
    )];
    for &opt in KvCacheType::all() {
        let selected = opt == app.setup_kv_cache;
        let style = if selected && kv_focused {
            Style::default()
                .fg(Color::Black)
                .bg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD)
        } else if selected {
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD | Modifier::UNDERLINED)
        } else {
            Style::default().fg(COLOR_TEXT_MUTED)
        };
        kv_spans.push(Span::styled(format!(" [ {} ] ", opt.label()), style));
        kv_spans.push(Span::raw(" "));
    }

    let mut lines = vec![
        Line::from(kv_spans),
        Line::from(""),
        Line::from(vec![
            Span::styled(
                if ctx_focused {
                    "▶ Context Window: "
                } else {
                    "  Context Window: "
                },
                Style::default()
                    .fg(if ctx_focused {
                        COLOR_PRIMARY
                    } else {
                        COLOR_TEXT_MUTED
                    })
                    .add_modifier(if ctx_focused {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ),
            Span::styled(
                format_tokens(ctx_size),
                Style::default()
                    .fg(COLOR_PRIMARY)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                if est.is_measured {
                    "  [measured on this machine]"
                } else {
                    "  [estimated — auto-calibrates on first run]"
                },
                Style::default().fg(if est.is_measured {
                    COLOR_SUCCESS
                } else {
                    COLOR_TEXT_MUTED
                }),
            ),
        ]),
        render_slider_line(app.setup_ctx_idx, slider_width, est.ram_offload_enabled),
        Line::from(Span::styled(
            format!(
                "   2K{:>w1$}32K{:>w2$}128K{:>w3$}1M",
                "",
                "",
                "",
                w1 = slider_width / 4,
                w2 = slider_width / 4,
                w3 = slider_width.saturating_sub(slider_width / 2 + 12).max(2),
            ),
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
        Line::from(vec![
            Span::styled(
                "Additional VRAM for Context: ",
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
            Span::styled(
                format!("+{}", format_mib_gib(est.kv_mib)),
                Style::default()
                    .fg(if est.ram_offload_enabled {
                        COLOR_WARNING
                    } else {
                        COLOR_SUCCESS
                    })
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                "Estimated GPU VRAM Usage:    ",
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
            Span::styled(
                format!(
                    "{} / {} total ({} usable)",
                    format_mib_gib(est.vram_total_est_mib),
                    format_mib_gib(est.total_vram_mib),
                    format_mib_gib(est.usable_vram_mib),
                ),
                Style::default().fg(COLOR_TEXT),
            ),
        ]),
    ];

    if est.ram_offload_enabled {
        lines.push(Line::from(vec![
            Span::styled(
                "⚠ RAM Offloading ENABLED:    ",
                Style::default()
                    .fg(COLOR_WARNING)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "+{} system RAM (of {} total RAM)",
                    format_mib_gib(est.ram_offload_mib),
                    format_mib_gib(est.system_ram_total_mib),
                ),
                Style::default()
                    .fg(COLOR_WARNING)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
    } else {
        lines.push(Line::from(vec![
            Span::styled(
                "Memory Mode:                 ",
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
            Span::styled(
                "Full GPU VRAM (no RAM offloading needed)",
                Style::default().fg(COLOR_SUCCESS),
            ),
        ]));
    }

    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "This VRAM/RAM budget is saved — switching models from Cobalt Agent auto-recalibrates context to match.",
        Style::default().fg(COLOR_TEXT_MUTED),
    )));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "[↑/↓] Focus  [←/→] Adjust  [k/Tab] KV Cache  [Enter] Launch  [Esc] Cancel",
        Style::default().fg(COLOR_TEXT_MUTED),
    )));

    let p = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(p, inner);
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui main dashboard screen renderer"
)]
fn render_dashboard(frame: &mut Frame<'_>, area: Rect, app: &mut TuiApp) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(48), Constraint::Percentage(52)])
        .split(area);

    // Left: models list
    let view_cat = app.state.config.read().engine.category();
    let slot_st = app.state.supervisor.state_for(view_cat);
    let active_id = if slot_st.running {
        slot_st.model_id
    } else {
        None
    };
    let items: Vec<ListItem<'_>> = if app.models.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "No models found. Drop .gguf files or ngram folders into your models directory.",
            Style::default().fg(COLOR_TEXT_MUTED),
        )))]
    } else {
        app.models
            .iter()
            .map(|m| {
                let is_active = active_id.as_deref() == Some(m.id.as_str());
                let mut spans = Vec::new();
                if is_active {
                    spans.push(Span::styled(
                        "● ",
                        Style::default()
                            .fg(COLOR_SUCCESS)
                            .add_modifier(Modifier::BOLD),
                    ));
                } else {
                    spans.push(Span::styled("◯ ", Style::default().fg(COLOR_TEXT_MUTED)));
                }
                spans.push(Span::styled(
                    &m.id,
                    Style::default().fg(COLOR_TEXT).add_modifier(if is_active {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
                ));
                if m.is_ngram_folder {
                    spans.push(Span::styled(
                        format!(
                            " [NGRAM/{}]",
                            m.config.ngram_storage.as_str().to_uppercase()
                        ),
                        Style::default().fg(COLOR_ACCENT),
                    ));
                }
                spans.push(Span::styled(
                    format!("  ({})", format_bytes(m.size_bytes)),
                    Style::default().fg(COLOR_TEXT_MUTED),
                ));
                ListItem::new(Line::from(spans))
            })
            .collect()
    };

    let dl_prog = app.state.downloads.progress();
    let dl_footer_h = if dl_prog
        .as_ref()
        .is_some_and(|d| d.active || d.status == "done")
    {
        5
    } else {
        3
    };
    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(6), Constraint::Length(dl_footer_h)])
        .split(cols[0]);

    let models_list = List::new(items)
        .block(
            Block::default()
                .title(Span::styled(
                    " Models ([Enter] Start  [c] Config  [d] Download  [s] Setup  [x] Stop  [q] Quit) ",
                    Style::default().fg(COLOR_TEXT),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(COLOR_BORDER))
                .style(Style::default().bg(COLOR_BG_PANEL)),
        )
        .highlight_symbol("▶ ")
        .highlight_style(
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        );
    frame.render_stateful_widget(models_list, left_chunks[0], &mut app.model_list_state);

    // Bottom of Models section: Download Supported Models button (+ compact live download gauge)
    if let Some(dp) = dl_prog.filter(|d| d.active || d.status == "done") {
        let fchunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(2), Constraint::Length(3)])
            .split(left_chunks[1]);
        let cog = tui_cog_char(dp.active);
        let pct = dp.percent.clamp(0.0, 100.0);
        let lbl = format!(" {} {}  {:.1}% ", cog, dp.model_id, pct);
        let gauge = Gauge::default()
            .gauge_style(
                Style::default()
                    .fg(if dp.status == "done" {
                        COLOR_SUCCESS
                    } else {
                        COLOR_PRIMARY
                    })
                    .bg(COLOR_BG),
            )
            .percent(pct_to_u16(pct))
            .label(lbl);
        frame.render_widget(gauge, fchunks[0]);
        let dl_btn = Paragraph::new(Line::from(Span::styled(
            "  [d]  ⬇ Download Supported Models  ",
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        )))
        .alignment(Alignment::Center)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(COLOR_PRIMARY))
                .style(Style::default().bg(COLOR_BG_PANEL)),
        );
        frame.render_widget(dl_btn, fchunks[1]);
    } else {
        let dl_btn = Paragraph::new(Line::from(Span::styled(
            "  [d]  ⬇ Download Supported Models  ",
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        )))
        .alignment(Alignment::Center)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(COLOR_PRIMARY))
                .style(Style::default().bg(COLOR_BG_PANEL)),
        );
        frame.render_widget(dl_btn, left_chunks[1]);
    }

    // Right: top metrics + (optional TTS Studio box for TTS engines) + bottom logs
    let show_tts = app.is_tts_mode();
    let right = if show_tts {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(7),
                Constraint::Length(14),
                Constraint::Min(5),
            ])
            .split(cols[1])
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(8), Constraint::Min(6)])
            .split(cols[1])
    };

    let mut metric_lines = vec![Line::from(vec![
        Span::styled("RAM: ", Style::default().fg(COLOR_TEXT_MUTED)),
        Span::styled(
            format!(
                "{} / {} MiB",
                app.metrics.ram_used_mib, app.metrics.ram_total_mib
            ),
            Style::default().fg(COLOR_TEXT),
        ),
    ])];
    if app.metrics.gpus.is_empty() {
        metric_lines.push(Line::from(Span::styled(
            "GPU: no NVIDIA GPU telemetry detected",
            Style::default().fg(COLOR_TEXT_MUTED),
        )));
    } else {
        for g in &app.metrics.gpus {
            metric_lines.push(Line::from(vec![
                Span::styled(
                    format!("GPU{}: ", g.index),
                    Style::default()
                        .fg(COLOR_PRIMARY)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(
                        "{} — {}/{} MiB | {}% | {}°C | {:.0}W",
                        g.name,
                        g.vram_used_mib,
                        g.vram_total_mib,
                        g.util_percent,
                        g.temp_c,
                        g.power_w
                    ),
                    Style::default().fg(COLOR_TEXT),
                ),
            ]));
        }
    }
    let metrics_widget = Paragraph::new(metric_lines).block(
        Block::default()
            .title(Span::styled(
                " Hardware Monitor ",
                Style::default().fg(COLOR_TEXT),
            ))
            .borders(Borders::ALL)
            .border_style(Style::default().fg(COLOR_BORDER))
            .style(Style::default().bg(COLOR_BG_PANEL)),
    );
    frame.render_widget(metrics_widget, right[0]);

    if show_tts {
        render_tts_studio_box(frame, right[1], app);
    }

    let logs = app.state.supervisor.recent_logs(24);
    let log_lines: Vec<Line<'_>> = logs
        .into_iter()
        .map(|l| Line::from(Span::styled(l, Style::default().fg(COLOR_TEXT_MUTED))))
        .collect();
    let logs_widget = Paragraph::new(log_lines)
        .block(
            Block::default()
                .title(Span::styled(
                    " Engine Logs ",
                    Style::default().fg(COLOR_TEXT),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(COLOR_BORDER))
                .style(Style::default().bg(COLOR_BG_PANEL)),
        )
        .wrap(Wrap { trim: false });
    frame.render_widget(logs_widget, if show_tts { right[2] } else { right[1] });
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui TTS Studio controls panel renderer"
)]
fn render_tts_studio_box(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let focused = app.tts_panel_focused;
    let border_color = if focused {
        COLOR_PRIMARY
    } else {
        Color::Magenta
    };
    let title = if focused {
        " TTS Studio Controls (:8082) [ACTIVE — Esc/Tab back] "
    } else {
        " TTS Studio Controls (:8082) [→ / Tab to enter] "
    };

    let voice_name = app
        .tts_voices
        .get(app.tts_voice_idx)
        .map_or("random", String::as_str);
    let temp_str = format!("{:.1}", f64::from(app.tts_temp_tenths) / 10.0);
    let top_p_str = format!("{:.2}", f64::from(app.tts_top_p_pct) / 100.0);
    let top_k = TTS_TOPK_STOPS.get(app.tts_top_k_idx).copied().unwrap_or(50);
    let ras = TTS_RAS_STOPS.get(app.tts_ras_idx).copied().unwrap_or(7);
    let scene_label = TTS_SCENES
        .get(app.tts_scene_idx)
        .map_or("Quiet room", |(lbl, _)| *lbl);

    let row_style = |idx: usize| -> Style {
        if focused && !app.tts_voice_picking && app.tts_row == idx {
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(COLOR_TEXT)
        }
    };
    let prefix = |idx: usize| -> &'static str {
        if focused && !app.tts_voice_picking && app.tts_row == idx {
            "▶ "
        } else {
            "  "
        }
    };

    let mut lines: Vec<Line<'_>> = if app.tts_voice_picking {
        let mut vlines = vec![Line::from(Span::styled(
            "Select Voice Clip (↑/↓ move · Enter select · Esc cancel):",
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ))];
        let max_vis = area.height.saturating_sub(4) as usize;
        let start = app
            .tts_voice_cursor
            .saturating_sub(max_vis.saturating_sub(1));
        for (i, v) in app
            .tts_voices
            .iter()
            .enumerate()
            .skip(start)
            .take(max_vis.max(1))
        {
            let is_cur = i == app.tts_voice_cursor;
            let is_sel = i == app.tts_voice_idx;
            let mark = if is_sel { "●" } else { "○" };
            let display = if v == "random" {
                "Random Voice (picks a random clip each time)".to_string()
            } else if v == "none" {
                "Model Default (no reference clip)".to_string()
            } else {
                v.clone()
            };
            vlines.push(Line::from(Span::styled(
                format!("{} {} {}", if is_cur { "▶" } else { " " }, mark, display),
                if is_cur {
                    Style::default()
                        .fg(COLOR_PRIMARY)
                        .add_modifier(Modifier::BOLD)
                } else if is_sel {
                    Style::default().fg(COLOR_SUCCESS)
                } else {
                    Style::default().fg(COLOR_TEXT)
                },
            )));
        }
        vlines
    } else {
        vec![
            Line::from(vec![
                Span::styled(format!("{}Speak: ", prefix(0)), row_style(0)),
                Span::styled(
                    if app.tts_input.is_empty() {
                        if focused && app.tts_row == 0 {
                            "█ (type text & hit Enter to speak)".to_string()
                        } else {
                            "(type text & hit Enter to speak)".to_string()
                        }
                    } else if focused && app.tts_row == 0 {
                        format!("{}█", app.tts_input)
                    } else {
                        app.tts_input.clone()
                    },
                    if app.tts_input.is_empty() {
                        Style::default().fg(COLOR_TEXT_MUTED)
                    } else {
                        Style::default()
                            .fg(COLOR_SUCCESS)
                            .add_modifier(Modifier::BOLD)
                    },
                ),
            ]),
            Line::from(vec![
                Span::styled(format!("{}Voice: ", prefix(1)), row_style(1)),
                Span::styled(
                    format!("[ {voice_name} ]"),
                    Style::default()
                        .fg(Color::Magenta)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(
                        "  ({} voices · ←/→ or Enter for list)",
                        app.tts_voices.len().saturating_sub(2)
                    ),
                    Style::default().fg(COLOR_TEXT_MUTED),
                ),
            ]),
            Line::from(vec![
                Span::styled(format!("{}Temp:  ", prefix(2)), row_style(2)),
                Span::styled(format!("{temp_str:<6}"), row_style(2)),
                Span::styled("  (←/→)", Style::default().fg(COLOR_TEXT_MUTED)),
            ]),
            Line::from(vec![
                Span::styled(format!("{}Top-P: ", prefix(3)), row_style(3)),
                Span::styled(format!("{top_p_str:<6}"), row_style(3)),
                Span::styled("  (←/→)", Style::default().fg(COLOR_TEXT_MUTED)),
            ]),
            Line::from(vec![
                Span::styled(format!("{}Top-K: ", prefix(4)), row_style(4)),
                Span::styled(
                    if top_k == 0 {
                        "Off".to_string()
                    } else {
                        top_k.to_string()
                    },
                    row_style(4),
                ),
            ]),
            Line::from(vec![
                Span::styled(format!("{}RAS:   ", prefix(5)), row_style(5)),
                Span::styled(
                    if ras == 0 {
                        "Off".to_string()
                    } else {
                        format!("win={ras}")
                    },
                    row_style(5),
                ),
            ]),
            Line::from(vec![
                Span::styled(format!("{}Scene: ", prefix(6)), row_style(6)),
                Span::styled(format!("[ {scene_label} ]"), row_style(6)),
            ]),
            Line::from(vec![
                Span::styled(format!("{}Stream:", prefix(7)), row_style(7)),
                Span::styled(
                    if app.tts_stream {
                        " [ ON ]"
                    } else {
                        " [ OFF ]"
                    },
                    Style::default()
                        .fg(if app.tts_stream {
                            COLOR_SUCCESS
                        } else {
                            COLOR_TEXT_MUTED
                        })
                        .add_modifier(Modifier::BOLD),
                ),
            ]),
        ]
    };

    lines.push(Line::from(Span::styled(
        format!("  {}", app.tts_status),
        Style::default().fg(COLOR_WARNING),
    )));

    let widget = Paragraph::new(lines)
        .block(
            Block::default()
                .title(Span::styled(
                    title,
                    Style::default()
                        .fg(border_color)
                        .add_modifier(Modifier::BOLD),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(border_color))
                .style(Style::default().bg(COLOR_BG_PANEL)),
        )
        .wrap(Wrap { trim: false });
    frame.render_widget(widget, area);
}

fn render_engram_modal(frame: &mut Frame<'_>, area: Rect, app: &mut TuiApp, model_id: &str) {
    let popup = centered_rect(76, 18, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            format!(" Ngram Model Setup — {model_id} "),
            Style::default()
                .fg(COLOR_ACCENT)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_ACCENT))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(4),
            Constraint::Length(2),
        ])
        .split(inner);

    let question = Paragraph::new(vec![
        Line::from(Span::styled(
            "Which One is the engram table? (Not the Model)",
            Style::default()
                .fg(COLOR_WARNING)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            "Ngram embeddings will run off NVMe/SSD by default (NOT RAM). Saved automatically.",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
    ]);
    frame.render_widget(question, chunks[0]);

    let items: Vec<ListItem<'_>> = app
        .engram_options
        .iter()
        .map(|(label, _)| {
            ListItem::new(Line::from(Span::styled(
                label.as_str(),
                Style::default().fg(COLOR_TEXT),
            )))
        })
        .collect();
    let list = List::new(items).highlight_symbol("▶ ").highlight_style(
        Style::default()
            .fg(COLOR_PRIMARY)
            .add_modifier(Modifier::BOLD),
    );
    frame.render_stateful_widget(list, chunks[1], &mut app.engram_list_state);

    let hints = Paragraph::new("[↑/↓] Select   [Enter] Save Default   [Esc] Cancel")
        .style(Style::default().fg(COLOR_TEXT_MUTED));
    frame.render_widget(hints, chunks[2]);
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui model-config modal renderer"
)]
fn render_model_config_modal(frame: &mut Frame<'_>, area: Rect, app: &TuiApp, model_id: &str) {
    let popup = centered_rect(76, 19, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            format!(" /modelconfig — {model_id} "),
            Style::default().fg(COLOR_INFO).add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_INFO))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let Some(m) = app.models.iter().find(|m| m.id == model_id) else {
        return;
    };

    let engram_name = m
        .config
        .engram_table_file
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("None");

    let stop_idx = ctx_stop_index(m.config.ctx_size);
    let est = estimate_context_memory(
        m.config.ctx_size,
        Some(m.id.as_str()),
        Some(m.size_bytes),
        &app.metrics,
    );
    let slider_width = (inner.width.saturating_sub(8) as usize).clamp(24, 52);

    let rows = [
        format!("Engram Table (Not the Model): {engram_name}"),
        format!(
            "Ngram Embedding Storage: {} (default NVMe/SSD)",
            m.config.ngram_storage.as_str().to_uppercase()
        ),
        format!(
            "Context Window (n_ctx): {}",
            format_tokens(m.config.ctx_size)
        ),
    ];

    let mut lines = vec![
        Line::from(vec![
            Span::styled("Model File: ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(
                m.config.model_file.display().to_string(),
                Style::default().fg(COLOR_TEXT),
            ),
        ]),
        Line::from(""),
    ];
    for (idx, row) in rows.iter().enumerate() {
        let style = if idx == app.config_cursor {
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(COLOR_TEXT)
        };
        let prefix = if idx == app.config_cursor {
            "▶ "
        } else {
            "  "
        };
        lines.push(Line::from(Span::styled(format!("{prefix}{row}"), style)));
    }
    lines.push(render_slider_line(
        stop_idx,
        slider_width,
        est.ram_offload_enabled,
    ));
    lines.push(Line::from(vec![
        Span::styled("  Additional VRAM: ", Style::default().fg(COLOR_TEXT_MUTED)),
        Span::styled(
            format!("+{}", format_mib_gib(est.kv_mib)),
            Style::default()
                .fg(if est.ram_offload_enabled {
                    COLOR_WARNING
                } else {
                    COLOR_SUCCESS
                })
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(
                "   (Est. {} / {} VRAM)",
                format_mib_gib(est.vram_total_est_mib),
                format_mib_gib(est.total_vram_mib)
            ),
            Style::default().fg(COLOR_TEXT_MUTED),
        ),
    ]));
    if est.ram_offload_enabled {
        lines.push(Line::from(vec![
            Span::styled(
                "  ⚠ RAM Offloading ENABLED: ",
                Style::default()
                    .fg(COLOR_WARNING)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "+{} RAM (of {} total)",
                    format_mib_gib(est.ram_offload_mib),
                    format_mib_gib(est.system_ram_total_mib)
                ),
                Style::default()
                    .fg(COLOR_WARNING)
                    .add_modifier(Modifier::BOLD),
            ),
        ]));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "[↑/↓] Select   [←/→] Snap Context   [Enter] Change / Toggle   [Esc] Close",
        Style::default().fg(COLOR_TEXT_MUTED),
    )));

    frame.render_widget(Paragraph::new(lines), inner);
}

fn render_exit_confirm_modal(frame: &mut Frame<'_>, area: Rect) {
    let popup = centered_rect(76, 7, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            " Close Cobalt Server ",
            Style::default()
                .fg(COLOR_WARNING)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_WARNING))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let lines = vec![
        Line::from(""),
        Line::from(Span::styled(
            "Are you sure you want to close Cobalt Server? Ctrl + C again to Close.",
            Style::default().fg(COLOR_TEXT).add_modifier(Modifier::BOLD),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "Press any other key to cancel",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
    ];
    let p = Paragraph::new(lines)
        .alignment(Alignment::Center)
        .wrap(Wrap { trim: true });
    frame.render_widget(p, inner);
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui launch-popup modal renderer"
)]
fn render_launch_popup_modal(frame: &mut Frame<'_>, area: Rect, app: &TuiApp, model_id: &str) {
    let popup = centered_rect(76, 16, area);
    frame.render_widget(Clear, popup);

    let block = Block::default()
        .title(Span::styled(
            " Launch Model — Select Engine ",
            Style::default()
                .fg(COBALT_WORD_COLOR)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COBALT_COG_COLOR))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let lora_summary = if app.lora_selected.is_empty() {
        "[None Selected]".to_string()
    } else {
        let names: Vec<String> = app
            .lora_selected
            .iter()
            .filter_map(|p| p.file_name().and_then(|n| n.to_str()).map(str::to_string))
            .collect();
        if names.len() == 1 {
            format!("[{}]", names[0])
        } else {
            format!("[{} selected: {}]", names.len(), names.join(", "))
        }
    };

    let eng_focused = app.launch_focus == 0;
    let lora_focused = app.launch_focus == 1;
    let back_focused = app.launch_focus == 2;
    let run_focused = app.launch_focus == 3;

    let sel_opt = app.launch_engine_options.get(app.launch_engine_idx);
    let eng_label = sel_opt.map_or_else(
        || app.selected_engine.display_name().to_string(),
        |o| {
            if o.recommended {
                format!("★ {} [RECOMMENDED]", o.display_name)
            } else {
                o.display_name.clone()
            }
        },
    );

    let eng_line = if eng_focused {
        Line::from(vec![
            Span::styled(
                " ▸ Engine:        ",
                Style::default()
                    .fg(COBALT_WORD_COLOR)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(" {eng_label} "),
                Style::default()
                    .fg(COLOR_BG)
                    .bg(COBALT_WORD_COLOR)
                    .add_modifier(Modifier::BOLD),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled("   Engine:        ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(
                eng_label,
                Style::default()
                    .fg(COLOR_SUCCESS)
                    .add_modifier(Modifier::BOLD),
            ),
        ])
    };

    let lora_line = if lora_focused {
        Line::from(vec![
            Span::styled(
                " ▸ LoRA Adapters: ",
                Style::default()
                    .fg(COBALT_WORD_COLOR)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                lora_summary,
                Style::default()
                    .fg(COLOR_BG)
                    .bg(COBALT_WORD_COLOR)
                    .add_modifier(Modifier::BOLD),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled("   LoRA Adapters: ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(
                lora_summary,
                Style::default().fg(if app.lora_selected.is_empty() {
                    COLOR_TEXT_MUTED
                } else {
                    COLOR_INFO
                }),
            ),
        ])
    };

    let back_span = if back_focused {
        Span::styled(
            "  Back  ",
            Style::default()
                .fg(COLOR_BG)
                .bg(COLOR_DANGER)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            "[ Back ]",
            Style::default()
                .fg(COLOR_DANGER)
                .add_modifier(Modifier::BOLD),
        )
    };

    let run_span = if run_focused {
        Span::styled(
            "  Run  ",
            Style::default()
                .fg(COLOR_BG)
                .bg(COLOR_SUCCESS)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            "[ Run ]",
            Style::default()
                .fg(COLOR_SUCCESS)
                .add_modifier(Modifier::BOLD),
        )
    };

    let flags_text = sel_opt
        .map(|o| format!("   Flags: {}", o.flags_summary))
        .unwrap_or_default();
    let reason_text = sel_opt
        .map(|o| format!("   Note:  {}", o.reason))
        .unwrap_or_default();

    let lines = vec![
        Line::from(""),
        Line::from(vec![
            Span::styled("   Model:         ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(
                model_id.to_string(),
                Style::default()
                    .fg(COLOR_PRIMARY)
                    .add_modifier(Modifier::BOLD),
            ),
        ]),
        Line::from(""),
        eng_line,
        Line::from(Span::styled(
            reason_text,
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(Span::styled(flags_text, Style::default().fg(COLOR_INFO))),
        Line::from(""),
        lora_line,
        Line::from(""),
        Line::from(vec![
            Span::raw("              "),
            back_span,
            Span::raw("        "),
            run_span,
        ]),
        Line::from(""),
        Line::from(Span::styled(
            "↑/↓: focus   ←/→/e: switch engine   Enter: select/run   Esc: cancel",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
    ];

    let p = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(p, inner);
}

fn render_select_audio_memory_modal(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &TuiApp,
    model_id: &str,
) {
    let popup = centered_rect(76, 17, area);
    frame.render_widget(Clear, popup);
    let block = Block::default()
        .title(Span::styled(
            format!(" Audio Compute & Memory — {model_id} "),
            Style::default()
                .fg(COLOR_ACCENT)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_ACCENT))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(popup);
    frame.render_widget(block, popup);

    let mode_lbl = if app.audio_cpu_only {
        "CPU Only (System RAM — 0 MiB GPU VRAM)"
    } else {
        "GPU (VRAM)"
    };
    let fmt_budget = |v: u64| {
        if v == 0 {
            "Auto (no explicit cap)".to_string()
        } else {
            format_mib_gib(v)
        }
    };
    let focus_line = |idx: usize, label: &str, val: String, color: Color| {
        let active = app.audio_modal_focus == idx;
        Line::from(vec![
            Span::styled(
                if active {
                    format!(" ▸ {label:<16} ")
                } else {
                    format!("   {label:<16} ")
                },
                Style::default()
                    .fg(if active { color } else { COLOR_TEXT_MUTED })
                    .add_modifier(if active {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ),
            Span::styled(
                val,
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ),
        ])
    };

    let vram_text = if app.audio_cpu_only {
        "0 MiB (GPU VRAM untouched)".to_string()
    } else {
        fmt_budget(app.audio_vram_limit_mib)
    };
    let vram_used: u64 = app.metrics.gpus.iter().map(|g| g.vram_used_mib).sum();
    let vram_total: u64 = app.metrics.gpus.iter().map(|g| g.vram_total_mib).sum();

    let lines = vec![
        Line::from(""),
        focus_line(
            0,
            "Compute Mode:",
            mode_lbl.to_string(),
            if app.audio_cpu_only {
                COLOR_SUCCESS
            } else {
                COLOR_PRIMARY
            },
        ),
        Line::from(""),
        focus_line(
            1,
            "GPU VRAM Limit:",
            vram_text,
            if app.audio_cpu_only {
                COLOR_TEXT_MUTED
            } else {
                COLOR_PRIMARY
            },
        ),
        Line::from(Span::styled(
            format!(
                "                    Live VRAM: {} / {}",
                format_mib_gib(vram_used),
                format_mib_gib(vram_total)
            ),
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
        focus_line(
            2,
            "System RAM Limit:",
            fmt_budget(app.audio_ram_limit_mib),
            COLOR_WARNING,
        ),
        Line::from(Span::styled(
            format!(
                "                    Live RAM:  {} / {}",
                format_mib_gib(app.metrics.ram_used_mib),
                format_mib_gib(app.metrics.ram_total_mib)
            ),
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "Saved per model — run audio on CPU/RAM to keep 100% VRAM free for LLMs.",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
        Line::from(Span::styled(
            "[↑/↓] Focus  [←/→/Space] Toggle/Adjust (512 MiB)  [Enter] Launch  [Esc] Cancel",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
    ];
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_lora_picker(frame: &mut Frame<'_>, area: Rect, app: &TuiApp, model_id: &str) {
    let lora_dir = default_lora_adapters_dir();
    let block = Block::default()
        .title(Span::styled(
            format!(" LoRA Adapters for {model_id} "),
            Style::default()
                .fg(COBALT_WORD_COLOR)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COBALT_COG_COLOR))
        .style(Style::default().bg(COLOR_BG_PANEL).fg(COLOR_TEXT));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let mut lines: Vec<Line<'_>> = vec![
        Line::from(vec![
            Span::styled(" Folder: ", Style::default().fg(COLOR_TEXT_MUTED)),
            Span::styled(
                lora_dir.display().to_string(),
                Style::default().fg(COLOR_INFO),
            ),
        ]),
        Line::from(Span::styled(
            " Drop .gguf LoRA adapter files in lora-adapters/ and press 'r' to rescan.",
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(""),
    ];

    if app.lora_available.is_empty() {
        lines.push(Line::from(Span::styled(
            "   No .gguf LoRA adapters found in lora-adapters/.",
            Style::default().fg(COLOR_WARNING),
        )));
    } else {
        for (idx, path) in app.lora_available.iter().enumerate() {
            let checked = app.lora_selected.iter().any(|p| p == path);
            let focused = app.lora_cursor == idx;
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("adapter.gguf")
                .to_string();
            let marker = if focused { " ▸ " } else { "   " };
            let box_str = if checked { "[x] " } else { "[ ] " };
            let box_color = if checked {
                COLOR_SUCCESS
            } else {
                COLOR_TEXT_MUTED
            };
            let name_style = if focused {
                Style::default()
                    .fg(COBALT_WORD_COLOR)
                    .add_modifier(Modifier::BOLD)
            } else if checked {
                Style::default().fg(COLOR_TEXT).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(COLOR_TEXT)
            };
            lines.push(Line::from(vec![
                Span::styled(marker, Style::default().fg(COBALT_WORD_COLOR)),
                Span::styled(box_str, Style::default().fg(box_color)),
                Span::styled(name, name_style),
            ]));
        }
    }

    lines.push(Line::from(""));
    let done_focused = app.lora_cursor >= app.lora_available.len();
    let done_span = if done_focused {
        Span::styled(
            "  Done (Back to Launch)  ",
            Style::default()
                .fg(COLOR_BG)
                .bg(COLOR_SUCCESS)
                .add_modifier(Modifier::BOLD),
        )
    } else {
        Span::styled(
            "[ Done (Back to Launch) ]",
            Style::default()
                .fg(COLOR_SUCCESS)
                .add_modifier(Modifier::BOLD),
        )
    };
    lines.push(Line::from(vec![Span::raw("   "), done_span]));
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        " ↑/↓: navigate   Space/Enter: check/uncheck   r: rescan   Esc/b: back",
        Style::default().fg(COLOR_TEXT_MUTED),
    )));

    let p = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(p, inner);
}

fn centered_rect(width: u16, height: u16, area: Rect) -> Rect {
    let w = width.min(area.width);
    let h = height.min(area.height);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    Rect::new(x, y, w, h)
}

fn tui_cog_frame() -> usize {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    ((ms / 160) % 4) as usize
}

fn tui_cog_char(spinning: bool) -> &'static str {
    const FRAMES: [&str; 4] = ["⚙", "✳", "⚙", "✴"];
    if !spinning {
        return "⚙";
    }
    FRAMES[tui_cog_frame()]
}

fn tui_cog_art(spinning: bool) -> [&'static str; 3] {
    const ART: [[&str; 3]; 4] = [
        ["  ┃  ", "━(●)━", "  ┃  "],
        [" ╲ ╱ ", " (●) ", " ╱ ╲ "],
        [" ╲│╱ ", "─(●)─", " ╱│╲ "],
        [" ╱ ╲ ", " (●) ", " ╲ ╱ "],
    ];
    if !spinning {
        return [" ╲│╱ ", "─(●)─", " ╱│╲ "];
    }
    ART[tui_cog_frame()]
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui download-progress banner renderer"
)]
fn render_tui_download_banner(
    frame: &mut Frame<'_>,
    area: Rect,
    dp: &crate::catalog::DownloadProgress,
) {
    let block = Block::default()
        .title(Span::styled(
            if dp.active {
                " Downloading Model ([c] Cancel) "
            } else if dp.status == "done" {
                " Download Complete ([c] Dismiss) "
            } else {
                " Download Status ([c] Dismiss) "
            },
            Style::default()
                .fg(if dp.status == "done" {
                    COLOR_SUCCESS
                } else if dp.active {
                    COLOR_PRIMARY
                } else {
                    COLOR_WARNING
                })
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(if dp.status == "done" {
            COLOR_SUCCESS
        } else {
            COLOR_PRIMARY
        }))
        .style(Style::default().bg(COLOR_BG_PANEL));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(7), Constraint::Min(10)])
        .split(inner);

    let art = tui_cog_art(dp.active);
    let cog_color = if dp.status == "done" {
        COLOR_SUCCESS
    } else {
        COLOR_PRIMARY
    };
    let cog_p = Paragraph::new(vec![
        Line::from(Span::styled(
            art[0],
            Style::default().fg(cog_color).add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            art[1],
            Style::default()
                .fg(COLOR_ACCENT)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            art[2],
            Style::default().fg(cog_color).add_modifier(Modifier::BOLD),
        )),
    ])
    .alignment(Alignment::Center);
    frame.render_widget(cog_p, cols[0]);

    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
        .split(cols[1]);

    let spd = if dp.speed_bps > 1024.0 {
        format!("{:.1} MB/s", dp.speed_bps / (1024.0 * 1024.0))
    } else {
        "—".into()
    };
    let eta = dp
        .eta_secs
        .map_or_else(|| "—".into(), crate::catalog::format_eta);
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(
                &dp.model_id,
                Style::default().fg(COLOR_TEXT).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    "  —  {} / {}  ·  {}  ·  ETA {}  ·  file {}/{}",
                    crate::catalog::format_gb(dp.bytes_downloaded),
                    crate::catalog::format_gb(dp.total_bytes),
                    spd,
                    eta,
                    dp.file_index,
                    dp.file_count
                ),
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
        ])),
        rows[0],
    );
    let pct = dp.percent.clamp(0.0, 100.0);
    let gauge = Gauge::default()
        .gauge_style(
            Style::default()
                .fg(if dp.status == "done" {
                    COLOR_SUCCESS
                } else {
                    COLOR_PRIMARY
                })
                .bg(COLOR_BG),
        )
        .percent(pct_to_u16(pct))
        .label(format!("{pct:.1}%"));
    frame.render_widget(gauge, rows[1]);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            &dp.message,
            Style::default().fg(COLOR_TEXT_MUTED),
        ))),
        rows[2],
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui model-download catalog renderer"
)]
fn render_download_catalog(frame: &mut Frame<'_>, area: Rect, app: &TuiApp) {
    let dp = app.state.downloads.progress();
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(if dp.is_some() {
            vec![Constraint::Length(5), Constraint::Min(8)]
        } else {
            vec![Constraint::Length(0), Constraint::Min(8)]
        })
        .split(area);
    if let Some(ref prog) = dp {
        render_tui_download_banner(frame, chunks[0], prog);
    }

    let cfg_view = app.state.config.read().clone();
    let cat_lbl = cfg_view.engine.category().as_str();
    let has_unc = app.dl_catalog.iter().any(|f| f.has_uncensored_variant);
    let block = Block::default()
        .title(Span::styled(
            format!(
                " ⬇ Download {} Models  ([↑/↓] Move  [Enter] Select{}  [Esc] Back) ",
                cat_lbl,
                if has_unc { "  [u/Space] Toggle" } else { "" }
            ),
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ))
        .borders(Borders::ALL)
        .border_style(Style::default().fg(COLOR_PRIMARY))
        .style(Style::default().bg(COLOR_BG_PANEL));
    let inner = block.inner(chunks[1]);
    frame.render_widget(block, chunks[1]);

    let mut lines: Vec<Line<'_>> = Vec::new();
    if has_unc {
        let cb_selected = app.dl_family_idx == 0;
        let cb_mark = if app.dl_uncensored {
            "[X] 🔓 No Refusals / Uncensored"
        } else {
            "[ ] 🔒 Refuses some Requests / Censored"
        };
        let cb_color = if app.dl_uncensored {
            COLOR_SUCCESS
        } else {
            COLOR_DANGER
        };
        let cb_style = if cb_selected {
            Style::default()
                .fg(cb_color)
                .add_modifier(Modifier::BOLD | Modifier::REVERSED)
        } else {
            Style::default().fg(cb_color).add_modifier(Modifier::BOLD)
        };
        lines.push(Line::from(vec![
            Span::raw(if cb_selected { "▶ " } else { "  " }),
            Span::styled(cb_mark, cb_style),
            Span::styled(
                "   (Enter / Space to toggle)",
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
        ]));
        lines.push(Line::from(""));
    }

    for (i, fam) in app.dl_catalog.iter().enumerate() {
        let sel = app.dl_family_idx == if has_unc { i + 1 } else { i };
        let v = fam.variant(app.dl_uncensored);
        let ptr = if sel { "▶ " } else { "  " };
        let name_style = if sel {
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(COLOR_TEXT).add_modifier(Modifier::BOLD)
        };
        let mut hdr = vec![
            Span::styled(ptr, name_style),
            Span::styled(&fam.name, name_style),
            Span::styled(
                format!("  [{} · {}]", v.publisher, v.repo),
                Style::default().fg(COLOR_ACCENT),
            ),
            Span::styled(
                format!("  ({} quants)", v.quants.len()),
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
        ];
        if fam.has_ngram_streaming {
            hdr.push(Span::styled(
                "  [SSD/NVMe N-Gram]",
                Style::default().fg(COLOR_SUCCESS),
            ));
        }
        if !v.companion_loras.is_empty() {
            hdr.push(Span::styled(
                "  [+Repair LoRA]",
                Style::default()
                    .fg(COLOR_WARNING)
                    .add_modifier(Modifier::BOLD),
            ));
        }
        lines.push(Line::from(hdr));
        lines.push(Line::from(vec![
            Span::raw("    "),
            Span::styled(
                format!(
                    "{}  ·  arch: {}  ·  native ctx: {}",
                    fam.params_summary, fam.architecture, fam.native_context_label
                ),
                Style::default().fg(COLOR_TEXT_MUTED),
            ),
        ]));
        lines.push(Line::from(vec![
            Span::raw("    "),
            Span::styled(&v.variant_note, Style::default().fg(COLOR_TEXT_MUTED)),
        ]));
        lines.push(Line::from(""));
    }

    let cfg = app.state.config.read().clone();
    let dest_root =
        crate::catalog::download_root_for(&cfg, cfg.engine.category(), Some(cfg.engine));
    lines.push(Line::from(Span::styled(
        if cfg.engine.category() == EngineCategory::Llm {
            format!(
                "  Destination: {}  ·  N-gram tables default to NVMe/SSD streaming  ·  LoRAs → ~/cobalt-server/lora-adapters/",
                dest_root.display()
            )
        } else {
            format!("  Destination: {}", dest_root.display())
        },
        Style::default().fg(COLOR_TEXT_MUTED),
    )));

    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

#[expect(
    clippy::too_many_lines,
    reason = "Cohesive ratatui quant-selection screen renderer"
)]
fn render_download_quants(frame: &mut Frame<'_>, area: Rect, app: &mut TuiApp, family_id: &str) {
    let Some(fam) = app.dl_catalog.iter().find(|f| f.id == family_id).cloned() else {
        return;
    };
    let v = fam.variant(app.dl_uncensored);
    let dp = app.state.downloads.progress();
    let has_lora = !v.companion_loras.is_empty();
    let is_llm = fam.category == EngineCategory::Llm;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(vec![
            Constraint::Length(if dp.is_some() { 5 } else { 0 }),
            Constraint::Length(if has_lora { 7 } else { 6 }),
            Constraint::Length(if is_llm { 5 } else { 0 }),
            Constraint::Min(6),
        ])
        .split(area);

    if let Some(ref prog) = dp {
        render_tui_download_banner(frame, chunks[0], prog);
    }

    // 1. Model stats
    let mut hdr_spans = vec![
        Span::styled(
            format!(" {} ", fam.name),
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" ({})  ", v.repo),
            Style::default().fg(COLOR_ACCENT),
        ),
    ];
    if fam.has_uncensored_variant {
        let cb = if app.dl_uncensored {
            "[X] 🔓 No Refusals / Uncensored [u]"
        } else {
            "[ ] 🔒 Refuses some Requests / Censored [u]"
        };
        hdr_spans.push(Span::styled(
            cb,
            Style::default()
                .fg(if app.dl_uncensored {
                    COLOR_SUCCESS
                } else {
                    COLOR_DANGER
                })
                .add_modifier(Modifier::BOLD),
        ));
    }
    let mut stats = vec![
        Line::from(hdr_spans),
        Line::from(Span::styled(
            format!(
                " Arch: {} ({})  |  Params: {}  |  License: {}",
                fam.architecture, fam.arch_summary, fam.params_summary, fam.license
            ),
            Style::default().fg(COLOR_TEXT),
        )),
        Line::from(Span::styled(
            format!(
                " Native Context: {}  |  Thinking: {}  |  Looping: {}",
                fam.native_context_label, fam.thinking_summary, fam.looping_summary
            ),
            Style::default().fg(COLOR_TEXT_MUTED),
        )),
        Line::from(Span::styled(
            format!(" N-Gram / Streaming: {}", fam.ngram_note),
            Style::default().fg(COLOR_SUCCESS),
        )),
    ];
    if has_lora {
        let lora_names: Vec<String> = v
            .companion_loras
            .iter()
            .map(|l| {
                format!(
                    "{} ({})",
                    l.filename,
                    crate::catalog::format_gb(l.size_bytes)
                )
            })
            .collect();
        stats.push(Line::from(Span::styled(
            format!(
                " ⚡ Auto-includes & attaches LoRA: {}",
                lora_names.join(", ")
            ),
            Style::default()
                .fg(COLOR_WARNING)
                .add_modifier(Modifier::BOLD),
        )));
    }
    frame.render_widget(
        Paragraph::new(stats).block(
            Block::default()
                .title(" Model Stats ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(COLOR_BORDER))
                .style(Style::default().bg(COLOR_BG_PANEL)),
        ),
        chunks[1],
    );

    // 2. KV Cache & Streaming Estimator
    let sel_q = app
        .dl_quant_state
        .selected()
        .and_then(|i| v.quants.get(i))
        .or_else(|| v.quants.first());
    if is_llm {
        if let Some(q) = sel_q {
            let est = crate::catalog::estimate_quant_memory(
                &fam,
                q,
                app.dl_ctx_size,
                app.dl_kv_cache,
                app.dl_kv_offload_ram,
                &app.metrics,
            );
            let fit_color = match est.fit.as_str() {
                "fits_vram" => COLOR_SUCCESS,
                "kv_ram" => COLOR_WARNING,
                _ => COLOR_DANGER,
            };
            let kv_lines = vec![
                Line::from(vec![
                    Span::styled(
                        format!(
                            " Context [←/→]: {}  ",
                            crate::catalog::format_ctx(est.ctx_size)
                        ),
                        Style::default()
                            .fg(COLOR_PRIMARY)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!(
                            "|  KV [k]: {}  ",
                            match app.dl_kv_cache {
                                KvCacheType::Fp16 => "FP16",
                                KvCacheType::Q8 => "Q8_0",
                                KvCacheType::Q4 => "Q4_0",
                            }
                        ),
                        Style::default().fg(COLOR_TEXT),
                    ),
                    Span::styled(
                        format!(
                            "|  KV Streaming/RAM [v]: {}  ",
                            if app.dl_kv_offload_ram { "ON" } else { "OFF" }
                        ),
                        Style::default().fg(if app.dl_kv_offload_ram {
                            COLOR_WARNING
                        } else {
                            COLOR_TEXT
                        }),
                    ),
                    Span::styled(
                        format!(
                            "|  Max in VRAM: {}",
                            if est.max_ctx_in_vram > 0 {
                                crate::catalog::format_ctx(est.max_ctx_in_vram)
                            } else {
                                "—".into()
                            }
                        ),
                        Style::default().fg(COLOR_ACCENT),
                    ),
                ]),
                Line::from(vec![
                    Span::styled(
                        format!(
                            " {} → Weights: {} + KV: {} + Compute: {}",
                            q.quant_id,
                            crate::catalog::format_mib_as_gb(est.weights_vram_mib),
                            crate::catalog::format_mib_as_gb(est.kv_cache_mib),
                            crate::catalog::format_mib_as_gb(est.compute_mib),
                        ),
                        Style::default().fg(COLOR_TEXT),
                    ),
                    Span::styled(
                        if est.nvme_streamed_mib > 0 {
                            format!(
                                " (+{} NVMe)",
                                crate::catalog::format_mib_as_gb(est.nvme_streamed_mib)
                            )
                        } else {
                            String::new()
                        },
                        Style::default().fg(COLOR_SUCCESS),
                    ),
                ]),
                Line::from(vec![
                    Span::styled(
                        format!(
                            " Needed VRAM: {} / {} usable{}",
                            crate::catalog::format_mib_as_gb(est.total_vram_needed_mib),
                            crate::catalog::format_mib_as_gb(est.usable_vram_mib),
                            if est.total_ram_needed_mib > 0 {
                                format!(
                                    "  ·  RAM: {}",
                                    crate::catalog::format_mib_as_gb(est.total_ram_needed_mib)
                                )
                            } else {
                                String::new()
                            }
                        ),
                        Style::default().fg(COLOR_TEXT_MUTED),
                    ),
                    Span::styled(
                        format!("   [{}]", est.fit_label),
                        Style::default().fg(fit_color).add_modifier(Modifier::BOLD),
                    ),
                ]),
            ];
            frame.render_widget(
                Paragraph::new(kv_lines).block(
                    Block::default()
                        .title(" KV Cache & Streaming Estimator ")
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(COLOR_PRIMARY))
                        .style(Style::default().bg(COLOR_BG_PANEL)),
                ),
                chunks[2],
            );
        }
    }

    // 3. Quants list
    let items: Vec<ListItem<'_>> = v
        .quants
        .iter()
        .map(|q| {
            let est = crate::catalog::estimate_quant_memory(
                &fam,
                q,
                app.dl_ctx_size,
                app.dl_kv_cache,
                app.dl_kv_offload_ram,
                &app.metrics,
            );
            let key = format!("{}::{}", fam.id, q.quant_id);
            let installed = *app
                .dl_installed
                .get(&key)
                .or_else(|| app.dl_installed.get(&q.model_id))
                .unwrap_or(&false);
            let fit_color = match est.fit.as_str() {
                "fits_vram" => COLOR_SUCCESS,
                "kv_ram" => COLOR_WARNING,
                _ => COLOR_DANGER,
            };
            let mut spans = vec![
                Span::styled(
                    format!("{:<16}", q.quant_id),
                    Style::default().fg(COLOR_TEXT).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{:<40}", q.size_label),
                    Style::default().fg(COLOR_ACCENT),
                ),
            ];
            if is_llm {
                spans.push(Span::styled(
                    format!(" [{:<13}]", est.fit_label),
                    Style::default().fg(fit_color),
                ));
            }
            if q.recommended {
                spans.push(Span::styled(
                    "  ★ REC",
                    Style::default()
                        .fg(COLOR_PRIMARY)
                        .add_modifier(Modifier::BOLD),
                ));
            }
            if installed {
                spans.push(Span::styled(
                    "  ✓ Installed",
                    Style::default()
                        .fg(COLOR_SUCCESS)
                        .add_modifier(Modifier::BOLD),
                ));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();

    let list = List::new(items)
        .block(
            Block::default()
                .title(Span::styled(
                    " Quantizations ([↑/↓] Select  [Enter] Download  [r] Refresh HF  [Esc] Back) ",
                    Style::default().fg(COLOR_TEXT),
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(COLOR_BORDER))
                .style(Style::default().bg(COLOR_BG_PANEL)),
        )
        .highlight_symbol("▶ ")
        .highlight_style(
            Style::default()
                .fg(COLOR_PRIMARY)
                .add_modifier(Modifier::BOLD),
        );
    frame.render_stateful_widget(list, chunks[3], &mut app.dl_quant_state);
}
