use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::config::{EngineCategory, EngineKind, CobaltServerConfig, NgramStorageMode, SavedModelConfig};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFileEntry {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredModel {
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
pub fn discover_models(cfg: &CobaltServerConfig) -> Vec<DiscoveredModel> {
    let mut results = Vec::new();
    let mut seen_ids = BTreeSet::new();

    for root in cfg.search_dirs() {
        if !root.is_dir() {
            continue;
        }
        scan_dir(&root, cfg, &mut results, &mut seen_ids, 0);
    }

    results.sort_by(|a, b| a.id.to_lowercase().cmp(&b.id.to_lowercase()));
    results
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
        EngineKind::Scream => matches!(upper, "SCREAM" | "BOTH"),
        EngineKind::Whisper => upper == "WHISPER",
        EngineKind::Higgs => upper == "HIGGS",
        EngineKind::Xtts => upper == "XTTS",
        EngineKind::AudioCpp => matches!(upper, "AUDIOCPP" | "AUDIO.CPP" | "AUDIO_CPP" | "AUDIO"),
        EngineKind::ComfyUi | EngineKind::Forge | EngineKind::SdCpp => {
            matches!(upper, "IMAGE" | "IMAGES" | "CHECKPOINTS" | "STABLE-DIFFUSION" | "SD" | "DIFFUSION")
        }
    }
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

    let active_cat = cfg.engine.category();

    for path in paths {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }

        if path.is_dir() {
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
                continue;
            }

            // Skip standalone tokenizer directory for Higgs Audio v2 (auto-paired with the generation model)
            if name.to_ascii_lowercase().contains("higgs-audio")
                && name.to_ascii_lowercase().contains("tokenizer")
            {
                continue;
            }

            // Higgs Audio v2 model directory (config.json + safetensors/index) — only for Higgs TTS
            if name.to_ascii_lowercase().contains("higgs")
                && path.join("config.json").is_file()
            {
                if cfg.engine == EngineKind::Higgs {
                    let id = name.to_string();
                    if seen_ids.insert(id.clone()) {
                        let folder_files = collect_model_files_in_folder(&path);
                        let total_size: u64 = folder_files.iter().map(|f| f.size_bytes).sum();
                        let mut saved = cfg.get_or_create_model_config(&id, &path, false);
                        saved.engine = Some(EngineKind::Higgs);
                        saved.confirmed = true;
                        out.push(DiscoveredModel {
                            id,
                            path,
                            is_ngram_folder: false,
                            folder_files,
                            size_bytes: total_size,
                            config: saved,
                            needs_engram_question: false,
                        });
                    }
                }
                continue;
            }

            // XTTS model directory containing config.json + model.pth (or speakers_xtts.pth) — only for XTTS
            if path.join("config.json").is_file()
                && (path.join("model.pth").is_file() || path.join("speakers_xtts.pth").is_file())
            {
                if cfg.engine == EngineKind::Xtts {
                    let id = name.to_string();
                    if seen_ids.insert(id.clone()) {
                        let folder_files = collect_model_files_in_folder(&path);
                        let total_size: u64 = folder_files.iter().map(|f| f.size_bytes).sum();
                        let mut saved = cfg.get_or_create_model_config(&id, &path, false);
                        saved.engine = Some(EngineKind::Xtts);
                        saved.confirmed = true;
                        out.push(DiscoveredModel {
                            id,
                            path,
                            is_ngram_folder: false,
                            folder_files,
                            size_bytes: total_size,
                            config: saved,
                            needs_engram_question: false,
                        });
                    }
                }
                continue;
            }

            // Scream-P100 DATA directory containing profile.json — only for Scream LLM
            let profile_json = path.join("profile.json");
            if profile_json.is_file() {
                if cfg.engine == EngineKind::Scream {
                    let id = name.to_string();
                    if seen_ids.insert(id.clone()) {
                        let folder_files = collect_model_files_in_folder(&path);
                        let total_size: u64 = folder_files.iter().map(|f| f.size_bytes).sum();
                        let mut saved = cfg.get_or_create_model_config(&id, &path, true);
                        saved.engine = Some(EngineKind::Scream);
                        out.push(DiscoveredModel {
                            id,
                            path,
                            is_ngram_folder: true,
                            folder_files,
                            size_bytes: total_size,
                            config: saved,
                            needs_engram_question: false,
                        });
                    }
                }
                continue;
            }

            // audio.cpp model directory (server.json or GGUF/safetensors/config.json) — only for AudioCpp
            if cfg.engine == EngineKind::AudioCpp {
                let server_json = path.join("server.json");
                let folder_files = collect_model_files_in_folder(&path);
                if server_json.is_file() || !folder_files.is_empty() || path.join("config.json").is_file() {
                    let id = name.to_string();
                    if seen_ids.insert(id.clone()) {
                        let total_size: u64 = folder_files.iter().map(|f| f.size_bytes).sum();
                        let primary = if server_json.is_file() {
                            server_json
                        } else {
                            path.clone()
                        };
                        let mut saved = cfg.get_or_create_model_config(&id, &primary, false);
                        saved.engine = Some(EngineKind::AudioCpp);
                        saved.confirmed = true;
                        out.push(DiscoveredModel {
                            id,
                            path,
                            is_ngram_folder: false,
                            folder_files,
                            size_bytes: total_size,
                            config: saved,
                            needs_engram_question: false,
                        });
                    }
                }
                continue;
            }

            // Generic model folder (ngram/engram embedded LLM model) — only for LLM engines!
            if active_cat != EngineCategory::Llm {
                continue;
            }
            let folder_files = collect_model_files_in_folder(&path);
            if folder_files.is_empty() {
                continue;
            }
            let id = name.to_string();
            if !seen_ids.insert(id.clone()) {
                continue;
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
        } else if path.is_file() {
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
                continue;
            }
            let id = clean_model_id(&path);
            if !seen_ids.insert(id.clone()) {
                continue;
            }
            let size_bytes = path.metadata().map(|m| m.len()).unwrap_or(0);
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
            let size_bytes = p.metadata().map(|m| m.len()).unwrap_or(0);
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
        lower.ends_with(".gguf")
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
        .map(|f| f.path.clone())
        .unwrap_or_default()
}

pub fn is_image_checkpoint(path: &Path) -> bool {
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
        .map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
}

pub fn is_json(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("json"))
        .unwrap_or(false)
}

pub fn is_whisper_bin(path: &Path, cfg: &CobaltServerConfig) -> bool {
    let is_bin = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("bin"))
        .unwrap_or(false);
    if !is_bin {
        return false;
    }
    if cfg.engine == crate::config::EngineKind::Whisper {
        return true;
    }
    let lower = path.to_string_lossy().to_ascii_lowercase();
    lower.contains("whisper") || lower.contains("ggml-")
}

pub fn clean_model_id(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string()
}

pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB)
    } else {
        format!("{:.0} MiB", bytes as f64 / MIB)
    }
}
