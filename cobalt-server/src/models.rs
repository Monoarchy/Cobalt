use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::config::{
    home_dir, CobaltServerConfig, EngineCategory, EngineKind, HomeCategory, NgramStorageMode,
    SavedModelConfig,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ModelFileEntry {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct DiscoveredModel {
    pub id: String,
    pub path: PathBuf,
    /// True if this model lives in a folder inside the models dir (assumed ngram/engram embedded model).
    pub is_ngram_folder: bool,
    /// Candidate files inside the folder (for choosing model vs engram table).
    pub folder_files: Vec<ModelFileEntry>,
    pub size_bytes: u64,
    /// Saved configuration (if already configured) or smart defaults.
    pub config: SavedModelConfig,
    /// Whether we need to ask the user "Which one is the engram table? (Not the Model)".
    pub needs_engram_question: bool,
}

/// Scan configured model directories for `.gguf` files and subdirectories.
///
/// Any subdirectory inside a models folder is treated as an ngram/engram-embedded model folder
/// (with NVMe/SSD direct streaming enabled by default, NOT RAM).
pub(crate) fn discover_models(cfg: &CobaltServerConfig) -> Vec<DiscoveredModel> {
    let mut results = Vec::new();
    let mut seen_ids = BTreeSet::new();

    for root in cfg.search_dirs() {
        if !root.is_dir() {
            continue;
        }
        scan_dir(&root, cfg, &mut results, &mut seen_ids, 0);
    }

    results.sort_by_key(|a| a.id.to_lowercase());
    results
}

/// Discover all models belonging to a top-level `HomeCategory` across all relevant
/// directories so users can browse models first and then pick the best engine.
pub(crate) fn discover_models_for_home_category(
    cfg: &CobaltServerConfig,
    home_cat: HomeCategory,
) -> Vec<DiscoveredModel> {
    let mut results = Vec::new();
    let mut seen_ids = BTreeSet::new();
    let home = home_dir();
    let legacy = home.join("Models");
    let base_cobalt = home.join("cobalt-server/models");

    let push_unique = |list: &mut Vec<PathBuf>, p: PathBuf| {
        if p.is_dir() && !list.contains(&p) {
            list.push(p);
        }
    };

    match home_cat {
        HomeCategory::Llm => {
            let mut roots = Vec::new();
            if cfg.engine.is_llm() {
                push_unique(&mut roots, cfg.models_dir.clone());
            }
            for d in &cfg.extra_model_dirs {
                push_unique(&mut roots, d.clone());
            }
            for sub in [
                "pxa",
                "scream",
                "llama",
                "llama-vulkan",
                "llama-rocm",
                "ik_llama",
                "mlx",
                "BOTH",
            ] {
                push_unique(&mut roots, base_cobalt.join(sub));
            }
            for sub in [
                "PXA",
                "SCREAM",
                "BOTH",
                "LLAMA",
                "IK_LLAMA",
                "IKLLAMA",
                "MLX",
            ] {
                push_unique(&mut roots, legacy.join(sub));
            }
            push_unique(&mut roots, legacy);

            for root in roots {
                let is_scream_root = root
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case("scream"));
                scan_llm_unified_dir(&root, cfg, &mut results, &mut seen_ids, 0, is_scream_root);
            }
        }
        HomeCategory::Tts => {
            let mut sub_configs: Vec<(PathBuf, EngineKind)> = Vec::new();
            if cfg.engine.category() == EngineCategory::Tts {
                sub_configs.push((cfg.models_dir.clone(), cfg.engine));
            }
            for (sub, eng) in [
                ("audiocpp", EngineKind::AudioCpp),
                ("higgs", EngineKind::Higgs),
                ("xtts", EngineKind::Xtts),
            ] {
                sub_configs.push((base_cobalt.join(sub), eng));
            }
            for (sub, eng) in [
                ("AUDIOCPP", EngineKind::AudioCpp),
                ("audiocpp", EngineKind::AudioCpp),
                ("AUDIO.CPP", EngineKind::AudioCpp),
                ("audio.cpp", EngineKind::AudioCpp),
                ("AUDIO", EngineKind::AudioCpp),
                ("audio", EngineKind::AudioCpp),
                ("HIGGS", EngineKind::Higgs),
                ("higgs", EngineKind::Higgs),
                ("XTTS", EngineKind::Xtts),
                ("xtts", EngineKind::Xtts),
            ] {
                sub_configs.push((legacy.join(sub), eng));
            }
            for d in &cfg.extra_model_dirs {
                sub_configs.push((d.clone(), EngineKind::AudioCpp));
            }
            let mut visited = BTreeSet::new();
            for (root, eng) in sub_configs {
                if !root.is_dir() || !visited.insert(root.clone()) {
                    continue;
                }
                let mut temp_cfg = cfg.clone();
                temp_cfg.engine = eng;
                scan_dir(&root, &temp_cfg, &mut results, &mut seen_ids, 0);
            }
        }
        HomeCategory::Stt => {
            let mut roots = Vec::new();
            if cfg.engine.category() == EngineCategory::Stt {
                push_unique(&mut roots, cfg.models_dir.clone());
            }
            push_unique(&mut roots, base_cobalt.join("whisper"));
            push_unique(&mut roots, legacy.join("WHISPER"));
            push_unique(&mut roots, legacy.join("whisper"));
            for d in &cfg.extra_model_dirs {
                push_unique(&mut roots, d.clone());
            }
            let mut temp_cfg = cfg.clone();
            temp_cfg.engine = EngineKind::Whisper;
            for root in roots {
                scan_dir(&root, &temp_cfg, &mut results, &mut seen_ids, 0);
            }
        }
        HomeCategory::ComfyUi => {
            let mut roots = Vec::new();
            push_unique(&mut roots, base_cobalt.join("image"));
            push_unique(&mut roots, home.join("ComfyUI/models/checkpoints"));
            push_unique(&mut roots, legacy.join("IMAGE"));
            push_unique(&mut roots, legacy.join("image"));
            for d in &cfg.extra_model_dirs {
                push_unique(&mut roots, d.clone());
            }
            let mut temp_cfg = cfg.clone();
            temp_cfg.engine = EngineKind::ComfyUi;
            for root in roots {
                scan_dir(&root, &temp_cfg, &mut results, &mut seen_ids, 0);
            }
        }
        HomeCategory::Image => {
            let img_eng = if matches!(cfg.engine, EngineKind::Forge | EngineKind::SdCpp) {
                cfg.engine
            } else {
                let detected = crate::engines::detect_engines(cfg);
                if detected
                    .iter()
                    .any(|d| d.kind == EngineKind::Forge && d.installed)
                {
                    EngineKind::Forge
                } else if detected
                    .iter()
                    .any(|d| d.kind == EngineKind::SdCpp && d.installed)
                {
                    EngineKind::SdCpp
                } else {
                    EngineKind::Forge
                }
            };
            let mut roots = Vec::new();
            push_unique(&mut roots, base_cobalt.join("image"));
            push_unique(
                &mut roots,
                home.join("stable-diffusion-webui-forge/models/Stable-diffusion"),
            );
            push_unique(&mut roots, legacy.join("IMAGE"));
            push_unique(&mut roots, legacy.join("image"));
            for d in &cfg.extra_model_dirs {
                push_unique(&mut roots, d.clone());
            }
            let mut temp_cfg = cfg.clone();
            temp_cfg.engine = img_eng;
            for root in roots {
                scan_dir(&root, &temp_cfg, &mut results, &mut seen_ids, 0);
            }
        }
    }

    results.sort_by_key(|a| a.id.to_lowercase());
    results
}

fn scan_llm_unified_dir(
    dir: &Path,
    cfg: &CobaltServerConfig,
    out: &mut Vec<DiscoveredModel>,
    seen_ids: &mut BTreeSet<String>,
    depth: usize,
    in_scream_dir: bool,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();

    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let upper = name.to_ascii_uppercase();
        if path.is_dir() {
            // Skip non-LLM category directories at top level of shared roots
            if depth == 0
                && matches!(
                    upper.as_str(),
                    "WHISPER"
                        | "HIGGS"
                        | "XTTS"
                        | "AUDIOCPP"
                        | "AUDIO.CPP"
                        | "AUDIO_CPP"
                        | "AUDIO"
                        | "IMAGE"
                        | "IMAGES"
                        | "CHECKPOINTS"
                        | "STABLE-DIFFUSION"
                        | "DIFFUSION"
                )
            {
                continue;
            }
            if depth == 0
                && matches!(
                    upper.as_str(),
                    "PXA" | "SCREAM" | "BOTH" | "LLAMA" | "IK_LLAMA" | "IKLLAMA" | "MLX"
                )
            {
                let sub_is_scream = in_scream_dir || upper == "SCREAM";
                scan_llm_unified_dir(&path, cfg, out, seen_ids, depth + 1, sub_is_scream);
                continue;
            }

            // Skip standalone Higgs/XTTS/audio.cpp folders if placed inside extra dirs
            let lower = name.to_ascii_lowercase();
            if lower.contains("higgs")
                || (path.join("config.json").is_file()
                    && (path.join("model.pth").is_file() || path.join("speakers_xtts.pth").is_file()))
            {
                continue;
            }

            // Scream-P100 folder (has profile.json, ternary scales.st+layer-00.st, or lives under SCREAM/)
            let is_puli_dir =
                path.join("scales.st").is_file() && path.join("layer-00.st").is_file();
            if path.join("profile.json").is_file() || is_puli_dir || in_scream_dir {
                let folder_files = collect_model_files_in_folder(&path);
                if folder_files.is_empty() {
                    continue;
                }
                let raw_id = if in_scream_dir && crate::config::is_inkling2_model(name) {
                    "Inkling-2-Mini-Scream".to_string()
                } else {
                    name.to_string()
                };
                if seen_ids.insert(raw_id.clone()) {
                    let total_size: u64 = folder_files.iter().map(|f| f.size_bytes).sum();
                    let mut saved = cfg.get_or_create_model_config(&raw_id, &path, true);
                    saved.engine = Some(EngineKind::Scream);
                    saved.confirmed = true;
                    out.push(DiscoveredModel {
                        id: raw_id,
                        path,
                        is_ngram_folder: true,
                        folder_files,
                        size_bytes: total_size,
                        config: saved,
                        needs_engram_question: false,
                    });
                }
                continue;
            }

            // Standard LLM / ngram folder
            let mut temp_cfg = cfg.clone();
            if !temp_cfg.engine.is_llm() {
                temp_cfg.engine = EngineKind::Pxa;
            }
            let name = name.to_string();
            scan_llm_model_folder(path, &name, &temp_cfg, out, seen_ids);
        } else if path.is_file() && is_gguf(&path) {
            let id = clean_model_id(&path);
            let lower = id.to_ascii_lowercase();
            if lower.starts_with("dflash")
                || lower.starts_with("dspark")
                || lower.starts_with("mmproj")
                || lower.contains("lora")
            {
                continue;
            }
            if !in_scream_dir && is_scream_only_artifact(&id) {
                continue;
            }
            if !seen_ids.insert(id.clone()) {
                continue;
            }
            let size_bytes = path.metadata().map_or(0, |m| m.len());
            let mut saved = cfg.get_or_create_model_config(&id, &path, false);
            if in_scream_dir {
                saved.engine = Some(EngineKind::Scream);
            }
            out.push(DiscoveredModel {
                id,
                path,
                is_ngram_folder: false,
                folder_files: Vec::new(),
                size_bytes,
                config: saved,
                needs_engram_question: false,
            });
        }
    }
}

fn is_scream_supported_model(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    if lower.contains("dflash")
        || lower.contains("dspark")
        || lower.contains("mmproj")
        || lower.contains("lora")
    {
        return false;
    }
    crate::config::is_inkling2_model(id)
        || crate::config::is_muse_glimmer_model(id)
        || crate::config::is_nemochonk_model(id)
        || crate::config::is_qwen4_model(id)
        || lower.contains("qwen3.5")
        || lower.contains("qwen3_5")
        || lower.contains("q35")
}

fn is_scream_only_artifact(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    lower.contains("nvfp4") || lower.starts_with("dflash") || lower.starts_with("dspark")
}

fn should_traverse_engine_subfolder(upper: &str, engine: EngineKind) -> bool {
    match engine {
        EngineKind::Pxa
        | EngineKind::Llama
        | EngineKind::LlamaVulkan
        | EngineKind::LlamaRocm
        | EngineKind::IkLlama
        | EngineKind::Mlx => {
            matches!(upper, "PXA" | "LLAMA" | "IK_LLAMA" | "IKLLAMA" | "BOTH")
        }
        EngineKind::Scream => upper == "SCREAM",
        EngineKind::Whisper => upper == "WHISPER",
        EngineKind::Higgs => upper == "HIGGS",
        EngineKind::Xtts => upper == "XTTS",
        EngineKind::AudioCpp => matches!(upper, "AUDIOCPP" | "AUDIO.CPP" | "AUDIO_CPP" | "AUDIO"),
        EngineKind::ComfyUi | EngineKind::Forge | EngineKind::SdCpp => {
            matches!(
                upper,
                "IMAGE" | "IMAGES" | "CHECKPOINTS" | "STABLE-DIFFUSION" | "SD" | "DIFFUSION"
            )
        }
    }
}

fn build_folder_model(
    id: String,
    path: PathBuf,
    engine: EngineKind,
    is_ngram_folder: bool,
    confirmed: bool,
    cfg: &CobaltServerConfig,
) -> DiscoveredModel {
    let folder_files = collect_model_files_in_folder(&path);
    let total_size: u64 = folder_files.iter().map(|f| f.size_bytes).sum();
    let mut saved = cfg.get_or_create_model_config(&id, &path, is_ngram_folder);
    saved.engine = Some(engine);
    if confirmed {
        saved.confirmed = true;
    }
    DiscoveredModel {
        id,
        path,
        is_ngram_folder,
        folder_files,
        size_bytes: total_size,
        config: saved,
        needs_engram_question: false,
    }
}

fn scan_audiocpp_folder(
    path: PathBuf,
    name: &str,
    cfg: &CobaltServerConfig,
    out: &mut Vec<DiscoveredModel>,
    seen_ids: &mut BTreeSet<String>,
) {
    let server_json = path.join("server.json");
    let folder_files = collect_model_files_in_folder(&path);
    if (server_json.is_file() || !folder_files.is_empty() || path.join("config.json").is_file())
        && seen_ids.insert(name.to_string())
    {
        let total_size: u64 = folder_files.iter().map(|f| f.size_bytes).sum();
        let primary = if server_json.is_file() {
            server_json
        } else {
            path.clone()
        };
        let mut saved = cfg.get_or_create_model_config(name, &primary, false);
        saved.engine = Some(EngineKind::AudioCpp);
        saved.confirmed = true;
        out.push(DiscoveredModel {
            id: name.to_string(),
            path,
            is_ngram_folder: false,
            folder_files,
            size_bytes: total_size,
            config: saved,
            needs_engram_question: false,
        });
    }
}

fn scan_llm_model_folder(
    path: PathBuf,
    name: &str,
    cfg: &CobaltServerConfig,
    out: &mut Vec<DiscoveredModel>,
    seen_ids: &mut BTreeSet<String>,
) {
    let folder_files = collect_model_files_in_folder(&path);
    if folder_files.is_empty() {
        return;
    }
    let id = name.to_string();
    if cfg.engine == EngineKind::Scream && !is_scream_supported_model(&id) {
        return;
    }
    if cfg.engine.category() == EngineCategory::Llm
        && cfg.engine != EngineKind::Scream
        && is_scream_only_artifact(&id)
    {
        return;
    }
    if !seen_ids.insert(id.clone()) {
        return;
    }
    let total_size: u64 = folder_files.iter().map(|f| f.size_bytes).sum();
    let primary_file = pick_default_model_file(&folder_files);
    let mut saved = cfg.get_or_create_model_config(&id, &primary_file, true);
    saved.is_ngram_folder = true;
    if saved.ngram_storage == NgramStorageMode::Nvme {
        // Default is always NVMe/SSD, never RAM unless user explicitly switches it.
    }
    let has_split_gguf = folder_files
        .iter()
        .any(|f| f.name.contains("00001-of-") && f.name.to_ascii_lowercase().ends_with(".gguf"));
    if crate::config::is_qwen4_model(&id) && has_split_gguf {
        // Qwen4 split GGUFs store the n-gram/PLE table in the final shard (00002-of-00002 / 00003-of-00003)
        // and stream it automatically off SSD/NVMe via PXA_PLE_DIRECT=1 + -ot per_layer_token_embd\.weight=CPU.
        saved.is_ngram_folder = true;
        saved.confirmed = true;
    }
    let needs_engram_question = folder_files.len() >= 2 && !saved.confirmed;

    out.push(DiscoveredModel {
        id,
        path,
        is_ngram_folder: true,
        folder_files,
        size_bytes: total_size,
        config: saved,
        needs_engram_question,
    });
}

fn scan_subdir(
    path: PathBuf,
    name: &str,
    cfg: &CobaltServerConfig,
    out: &mut Vec<DiscoveredModel>,
    seen_ids: &mut BTreeSet<String>,
    depth: usize,
) {
    // Engine category folders (PXA, SCREAM, BOTH, LLAMA, WHISPER, HIGGS, XTTS, AUDIOCPP) at top level
    // are only traversed when they match the currently active engine/category.
    let upper = name.to_ascii_uppercase();
    if depth == 0
        && matches!(
            upper.as_str(),
            "PXA"
                | "SCREAM"
                | "BOTH"
                | "LLAMA"
                | "IK_LLAMA"
                | "IKLLAMA"
                | "WHISPER"
                | "HIGGS"
                | "XTTS"
                | "AUDIOCPP"
                | "AUDIO.CPP"
                | "AUDIO_CPP"
                | "AUDIO"
        )
    {
        if should_traverse_engine_subfolder(&upper, cfg.engine) {
            scan_dir(&path, cfg, out, seen_ids, depth + 1);
        }
        return;
    }

    let lower = name.to_ascii_lowercase();
    // Skip standalone tokenizer directory for Higgs Audio v2 (auto-paired with the generation model)
    if lower.contains("higgs-audio") && lower.contains("tokenizer") {
        return;
    }

    // Higgs Audio v2 model directory (config.json + safetensors/index) — only for Higgs TTS
    if lower.contains("higgs") && path.join("config.json").is_file() {
        if cfg.engine == EngineKind::Higgs && seen_ids.insert(name.to_string()) {
            out.push(build_folder_model(
                name.to_string(),
                path,
                EngineKind::Higgs,
                false,
                true,
                cfg,
            ));
        }
        return;
    }

    // XTTS model directory containing config.json + model.pth (or speakers_xtts.pth) — only for XTTS
    if path.join("config.json").is_file()
        && (path.join("model.pth").is_file() || path.join("speakers_xtts.pth").is_file())
    {
        if cfg.engine == EngineKind::Xtts && seen_ids.insert(name.to_string()) {
            out.push(build_folder_model(
                name.to_string(),
                path,
                EngineKind::Xtts,
                false,
                true,
                cfg,
            ));
        }
        return;
    }

    // Scream-P100 DATA directory containing profile.json or ternary scales.st+layer-00.st — only for Scream LLM
    if path.join("profile.json").is_file()
        || (path.join("scales.st").is_file() && path.join("layer-00.st").is_file())
    {
        if cfg.engine == EngineKind::Scream && seen_ids.insert(name.to_string()) {
            out.push(build_folder_model(
                name.to_string(),
                path,
                EngineKind::Scream,
                true,
                false,
                cfg,
            ));
        }
        return;
    }

    // audio.cpp model directory (server.json or GGUF/safetensors/config.json) — only for AudioCpp
    if cfg.engine == EngineKind::AudioCpp {
        scan_audiocpp_folder(path, name, cfg, out, seen_ids);
        return;
    }

    // Generic model folder (ngram/engram embedded LLM model) — only for LLM engines!
    if cfg.engine.category() == EngineCategory::Llm {
        scan_llm_model_folder(path, name, cfg, out, seen_ids);
    }
}

fn scan_file(
    path: PathBuf,
    cfg: &CobaltServerConfig,
    out: &mut Vec<DiscoveredModel>,
    seen_ids: &mut BTreeSet<String>,
) {
    let active_cat = cfg.engine.category();
    // Isolate single-file models strictly by active engine category
    let include_file = match cfg.engine {
        EngineKind::AudioCpp => is_gguf(&path) || is_json(&path),
        _ => match active_cat {
            EngineCategory::Llm => is_gguf(&path),
            EngineCategory::Stt => is_whisper_bin(&path, cfg),
            EngineCategory::Tts => false,
            EngineCategory::Image => is_image_checkpoint(&path),
        },
    };
    if !include_file {
        return;
    }
    let id = clean_model_id(&path);
    if cfg.engine == EngineKind::Scream && !is_scream_supported_model(&id) {
        return;
    }
    if active_cat == EngineCategory::Llm
        && cfg.engine != EngineKind::Scream
        && is_scream_only_artifact(&id)
    {
        return;
    }
    if !seen_ids.insert(id.clone()) {
        return;
    }
    let size_bytes = path.metadata().map_or(0, |m| m.len());
    let mut saved = cfg.get_or_create_model_config(&id, &path, false);
    if active_cat == EngineCategory::Stt {
        saved.engine = Some(EngineKind::Whisper);
    } else if active_cat == EngineCategory::Image {
        saved.engine = Some(cfg.engine);
    } else if cfg.engine == EngineKind::AudioCpp {
        saved.engine = Some(EngineKind::AudioCpp);
    }
    out.push(DiscoveredModel {
        id,
        path,
        is_ngram_folder: false,
        folder_files: Vec::new(),
        size_bytes,
        config: saved,
        needs_engram_question: false,
    });
}

fn scan_dir(
    dir: &Path,
    cfg: &CobaltServerConfig,
    out: &mut Vec<DiscoveredModel>,
    seen_ids: &mut BTreeSet<String>,
    depth: usize,
) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();

    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }

        if path.is_dir() {
            let name = name.to_string();
            scan_subdir(path, &name, cfg, out, seen_ids, depth);
        } else if path.is_file() {
            scan_file(path, cfg, out, seen_ids);
        }
    }
}

fn collect_model_files_in_folder(folder: &Path) -> Vec<ModelFileEntry> {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(
            ext.as_str(),
            "gguf" | "bin" | "safetensors" | "pth" | "ple" | "engram" | "ngram" | "dat"
        ) {
            let name = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("unknown")
                .to_string();
            let size_bytes = p.metadata().map_or(0, |m| m.len());
            files.push(ModelFileEntry {
                name,
                path: p,
                size_bytes,
            });
        }
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    files
}

/// Prefer `-00001-of-` shard or the largest `.gguf` that doesn't look like an engram/ngram table.
fn pick_default_model_file(files: &[ModelFileEntry]) -> PathBuf {
    if let Some(shard1) = files
        .iter()
        .find(|f| f.name.contains("00001-of-") && f.name.to_ascii_lowercase().ends_with(".gguf"))
    {
        return shard1.path.clone();
    }
    if let Some(non_table) = files.iter().find(|f| {
        let lower = f.name.to_ascii_lowercase();
        Path::new(&lower)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            && !lower.contains("engram")
            && !lower.contains("ngram")
            && !lower.contains("table")
            && !lower.contains("ple")
    }) {
        return non_table.path.clone();
    }
    files
        .iter()
        .max_by_key(|f| f.size_bytes)
        .map_or_default(|f| f.path.clone())
}

pub(crate) fn is_image_checkpoint(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(ext.as_str(), "safetensors" | "ckpt" | "gguf")
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

pub(crate) fn is_json(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
}

pub(crate) fn is_whisper_bin(path: &Path, cfg: &CobaltServerConfig) -> bool {
    let is_bin = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("bin"));
    if !is_bin {
        return false;
    }
    if cfg.engine == EngineKind::Whisper {
        return true;
    }
    let lower = path.to_string_lossy().to_ascii_lowercase();
    lower.contains("whisper") || lower.contains("ggml-")
}

pub(crate) fn clean_model_id(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string()
}

#[expect(
    clippy::cast_precision_loss,
    reason = "display-only byte size formatting tolerates f64 rounding above 2^52"
)]
pub(crate) fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let bytes_f = bytes as f64;
    if bytes_f >= GIB {
        format!("{:.1} GiB", bytes_f / GIB)
    } else {
        format!("{:.0} MiB", bytes_f / MIB)
    }
}
