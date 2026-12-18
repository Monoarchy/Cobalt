use anyhow::{bail, Context, Result};
use clap::{Args, Subcommand};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::config::{EngineCategory, EngineKind, KvCacheType, NgramStorageMode};

#[derive(Args, Debug)]
pub(crate) struct CtlArgs {
    /// Base URL of the running Cobalt Server (overrides --category default port)
    #[arg(long)]
    pub url: Option<String>,

    /// Target category slot when --url is not provided (llm=:8080 | stt=:8081 | tts=:8082)
    #[arg(long, default_value = "llm")]
    pub category: String,

    /// Optional Bearer API key (falls back to `COBALT_API_KEY` env var)
    #[arg(long)]
    pub api_key: Option<String>,

    /// Pretty-print JSON output (default true)
    #[arg(long, default_value_t = false)]
    pub compact: bool,

    #[command(subcommand)]
    pub command: CtlCommand,
}

#[derive(Subcommand, Debug)]
pub(crate) enum CtlCommand {
    /// Show server status, all 3 concurrent engine slots, PIDs, and GPU/RAM metrics
    Status,
    /// Check /health for the target category slot
    Health,
    /// List discovered models for the target category slot
    Models,
    /// Load or switch a model into its category slot (leaves other categories running)
    Load {
        /// Model ID to load
        model_id: String,
        /// Optional engine override (pxa | scream | llama | llama-vulkan | llama-rocm | `ik_llama` | mlx | whisper | higgs | xtts | audiocpp)
        #[arg(long)]
        engine: Option<String>,
        /// Wait until the engine passes /health (up to 120s)
        #[arg(long)]
        wait: bool,
    },
    /// Stop one category slot (default: --category) or all running engines
    Stop {
        /// Stop all 3 engine slots (LLM, STT, TTS)
        #[arg(long)]
        all: bool,
        /// Specific category to stop (llm | stt | tts | all)
        #[arg(long)]
        target: Option<String>,
    },
    /// Print the saved `SavedModelConfig` for a model ID
    GetConfig {
        /// Model ID
        model_id: String,
    },
    /// Edit model flags/configuration live and optionally reload the engine
    SetFlags {
        /// Model ID
        model_id: String,
        #[arg(long)]
        engine: Option<String>,
        #[arg(long)]
        ctx: Option<u32>,
        /// KV cache precision: fp16 | q8 | q4
        #[arg(long)]
        kv_cache: Option<String>,
        /// Offload KV cache to system RAM (true | false)
        #[arg(long)]
        kv_offload_ram: Option<bool>,
        /// GPU layers: auto | 999 | 0 | <N>
        #[arg(long)]
        ngl: Option<String>,
        /// N-gram / PLE storage mode: nvme | ram
        #[arg(long)]
        ngram: Option<String>,
        /// Loop pass count for looped models (0 = default)
        #[arg(long)]
        loops: Option<u32>,
        /// Default reasoning effort (off | low | medium | high | xhigh | default)
        #[arg(long)]
        effort: Option<String>,
        /// Global CPU thread count
        #[arg(long)]
        threads: Option<u32>,
        /// Replace `extra_args` using whitespace-separated tokens (e.g. --set-args "-b 4096 -ub 4096 -fa on")
        #[arg(long, allow_hyphen_values = true)]
        set_args: Option<String>,
        /// Append a single extra CLI arg (repeatable, e.g. --add-arg=-fa --add-arg=on)
        #[arg(long = "add-arg", allow_hyphen_values = true)]
        add_args: Vec<String>,
        /// Remove a matching extra CLI arg (repeatable)
        #[arg(long = "remove-arg", allow_hyphen_values = true)]
        remove_args: Vec<String>,
        /// Clear all `extra_args`
        #[arg(long)]
        clear_args: bool,
        /// Replace `LoRA` adapter paths (repeatable)
        #[arg(long = "lora")]
        loras: Vec<PathBuf>,
        /// Clear all `LoRA` adapters
        #[arg(long)]
        clear_loras: bool,
        /// Reload/start the model after saving flags
        #[arg(long)]
        reload: bool,
        /// Wait until healthy after reload (implies --reload)
        #[arg(long)]
        wait: bool,
    },
    /// Fetch recent engine console logs from the running server
    Logs {
        /// Number of recent lines (1..500)
        #[arg(long, default_value_t = 100)]
        lines: usize,
        /// Optional case-insensitive substring filter
        #[arg(long)]
        filter: Option<String>,
    },
    /// Fetch recent structured errors from the running server
    Errors {
        /// Maximum number of errors (1..1000)
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    /// Clear the LLM KV cache slot (POST /v1/context/clear)
    ClearContext,
    /// Send a one-shot chat completion for sanity checking output
    Chat {
        /// User prompt
        prompt: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 128)]
        max_tokens: u32,
        #[arg(long)]
        effort: Option<String>,
        #[arg(long, default_value_t = 0.0)]
        temperature: f64,
    },
    /// Run a reproducible prompt-eval + decode throughput benchmark and output JSON
    Bench {
        #[arg(long)]
        model: Option<String>,
        /// Approximate prompt length in tokens (uses repeated neutral text)
        #[arg(long, default_value_t = 512)]
        prompt_tokens: usize,
        /// Tokens to generate per measured run
        #[arg(long, default_value_t = 64)]
        max_tokens: u32,
        /// Number of measured runs (after 1 tiny warmup)
        #[arg(long, default_value_t = 3)]
        runs: usize,
        /// Reasoning effort to send (default: off for pure decode speed)
        #[arg(long, default_value = "off")]
        effort: String,
        /// Per-request timeout in seconds
        #[arg(long, default_value_t = 180)]
        timeout: u64,
    },
    /// Stream new structured errors (and optionally engine log lines) as JSON Lines until Ctrl-C
    Watch {
        /// Poll interval in milliseconds
        #[arg(long, default_value_t = 1000)]
        interval_ms: u64,
        /// Also stream new engine console log lines
        #[arg(long)]
        logs: bool,
        /// Stop after N seconds (default: run until Ctrl-C)
        #[arg(long)]
        duration: Option<u64>,
    },
    /// Automated flag sweep: apply each variant, reload, wait healthy, benchmark, and emit JSONL results
    ///
    /// A variant is a whitespace-separated list of engine args, optionally mixed with structured
    /// Cobalt settings: @ctx=<N> @kv=<fp16|q8|q4> @ngl=<auto|N> @threads=<N> @kv-offload=<true|false>
    /// @ngram=<nvme|ram> @engine=<kind>. Example: --variant "-fa on -b 2048 -ub 512 @kv=q8"
    Sweep {
        /// Model ID to tune
        model: String,
        /// Variant to test (repeatable)
        #[arg(long = "variant", allow_hyphen_values = true)]
        variants: Vec<String>,
        /// File with one variant per line ('#' comments and blank lines ignored)
        #[arg(long)]
        variants_file: Option<PathBuf>,
        /// Skip the automatic "baseline" run using the model's current flags
        #[arg(long)]
        no_baseline: bool,
        /// Optimisation objective used to pick the winner: tg | pp | balanced
        #[arg(long, default_value = "balanced")]
        objective: String,
        /// Keep the winning variant applied (default: restore the original flags)
        #[arg(long)]
        apply_best: bool,
        /// Append every result line to this JSONL file as well as stdout
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 512)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 64)]
        max_tokens: u32,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        #[arg(long, default_value = "off")]
        effort: String,
        #[arg(long, default_value_t = 300)]
        timeout: u64,
    },
    /// Print this host's hardware fingerprint (local hardware DB) as JSON
    Hw,
    /// Export a contribution-ready tuning profile (hardware + engine + flags + benchmark) as JSON
    Profile {
        /// Model ID (default: the model running in the target slot)
        #[arg(long)]
        model: Option<String>,
        /// Use an existing `ctl bench` JSON output instead of running a fresh benchmark
        #[arg(long)]
        bench_file: Option<PathBuf>,
        /// Directory to write into (default: ./tuning/profiles)
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Print the profile to stdout only (do not write a file)
        #[arg(long)]
        stdout: bool,
        /// Contributor handle (GitHub username) recorded in the profile
        #[arg(long)]
        contributor: Option<String>,
        /// Agent / tool that produced the profile (e.g. "claude-code", "gemini-cli", "manual")
        #[arg(long)]
        agent: Option<String>,
        /// Free-form notes (what was tried, caveats)
        #[arg(long)]
        notes: Option<String>,
        #[arg(long, default_value_t = 512)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 64)]
        max_tokens: u32,
        #[arg(long, default_value_t = 3)]
        runs: usize,
    },
    /// Apply the flags from a tuning profile JSON to a local model
    ApplyProfile {
        /// Path to a profile JSON (e.g. tuning/profiles/.../model.json)
        file: PathBuf,
        /// Local model ID to apply to (default: profile.model.id)
        #[arg(long)]
        model: Option<String>,
        /// Reload the engine after applying
        #[arg(long)]
        reload: bool,
        /// Wait until healthy after reload (implies --reload)
        #[arg(long)]
        wait: bool,
    },
}

pub(crate) fn parse_kv(s: &str) -> Result<KvCacheType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "fp16" | "f16" => Ok(KvCacheType::Fp16),
        "q8" | "q8_0" => Ok(KvCacheType::Q8),
        "q4" | "q4_0" => Ok(KvCacheType::Q4),
        other => bail!("Invalid kv-cache '{other}'. Expected: fp16 | q8 | q4"),
    }
}

pub(crate) fn parse_ngram(s: &str) -> Result<NgramStorageMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nvme" | "ssd" | "disk" => Ok(NgramStorageMode::Nvme),
        "ram" | "mem" | "memory" => Ok(NgramStorageMode::Ram),
        other => bail!("Invalid ngram mode '{other}'. Expected: nvme | ram"),
    }
}

fn print_json(val: &Value, compact: bool) {
    if compact {
        println!("{}", serde_json::to_string(val).unwrap_or_default());
    } else {
        println!("{}", serde_json::to_string_pretty(val).unwrap_or_default());
    }
}

fn with_auth(req: reqwest::RequestBuilder, api_key: Option<&str>) -> reqwest::RequestBuilder {
    if let Some(k) = api_key {
        if !k.trim().is_empty() {
            return req.bearer_auth(k.trim());
        }
    }
    req
}

#[expect(
    clippy::too_many_arguments,
    reason = "benchmark runner accepts independent CLI tuning parameters"
)]
#[expect(
    clippy::too_many_lines,
    reason = "cohesive benchmark loop with warmup, timing, and summary aggregation"
)]
async fn run_bench(
    base: &str,
    api_key: Option<&str>,
    model: Option<String>,
    prompt_tokens: usize,
    max_tokens: u32,
    runs: usize,
    effort: &str,
    timeout: u64,
) -> Result<Value> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(timeout))
        .build()?;
    let st: Value = with_auth(client.get(format!("{base}/api/v1/cobalt/status")), api_key)
        .send()
        .await
        .with_context(|| format!("Failed to reach Cobalt Server at {base}"))?
        .json()
        .await?;
    let model_id = model.unwrap_or_else(|| {
        st.pointer("/backend/model_id")
            .and_then(|s| s.as_str())
            .unwrap_or("default")
            .to_string()
    });
    let engine = st
        .pointer("/backend/engine")
        .and_then(|s| s.as_str())
        .unwrap_or("unknown")
        .to_string();
    let vram_used_mib: u64 = st
        .pointer("/metrics/gpus")
        .and_then(|g| g.as_array())
        .map_or(0, |arr| {
            arr.iter()
                .filter_map(|x| x.get("vram_used_mib").and_then(Value::as_u64))
                .sum()
        });

    // Build neutral filler prompt (~1 token per word/piece)
    let chunk = "The quick brown fox jumps over the lazy dog while benchmarking local inference throughput. ";
    let approx_words = prompt_tokens.max(16);
    let mut prompt = String::with_capacity(approx_words * 6);
    while prompt.split_whitespace().count() < approx_words {
        prompt.push_str(chunk);
    }
    prompt.push_str("Now summarize the text above in one short paragraph.");

    // 1 tiny warmup
    let _unused = with_auth(client.post(format!("{base}/v1/chat/completions")), api_key)
        .json(&json!({
            "model": model_id,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "reasoning_effort": effort,
        }))
        .send()
        .await;

    let mut run_results = Vec::new();
    let mut pp_vals = Vec::new();
    let mut tg_vals = Vec::new();
    for i in 0..runs.max(1) {
        let _unused = with_auth(client.post(format!("{base}/v1/context/clear")), api_key)
            .send()
            .await;
        let t0 = Instant::now();
        let resp = with_auth(client.post(format!("{base}/v1/chat/completions")), api_key)
            .json(&json!({
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "reasoning_effort": effort,
            }))
            .send()
            .await?;
        let elapsed = t0.elapsed().as_secs_f64();
        let http_status = resp.status().as_u16();
        let v: Value = resp.json().await.unwrap_or_else(|_| json!({}));
        if http_status >= 400 {
            bail!(
                "benchmark request failed (HTTP {}): {}",
                http_status,
                v.get("error").cloned().unwrap_or(v)
            );
        }
        let p_tok = v
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let c_tok = v
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        #[expect(
            clippy::cast_precision_loss,
            reason = "token counts fit well within f64 mantissa for tok/s metrics"
        )]
        let p_tok_f64 = p_tok as f64;
        #[expect(
            clippy::cast_precision_loss,
            reason = "token counts fit well within f64 mantissa for tok/s metrics"
        )]
        let c_tok_f64 = c_tok as f64;
        let pp_tps = v
            .pointer("/timings/prompt_per_second")
            .and_then(Value::as_f64)
            .or_else(|| {
                let ms = v.pointer("/timings/prompt_ms").and_then(Value::as_f64)?;
                if ms > 0.0 {
                    Some(p_tok_f64 / (ms / 1000.0))
                } else {
                    None
                }
            });
        let tg_tps = v
            .pointer("/timings/predicted_per_second")
            .and_then(Value::as_f64)
            .or_else(|| {
                let ms = v.pointer("/timings/predicted_ms").and_then(Value::as_f64)?;
                if ms > 0.0 {
                    Some(c_tok_f64 / (ms / 1000.0))
                } else {
                    None
                }
            })
            .or_else(|| {
                if elapsed > 0.0 {
                    Some(c_tok_f64 / elapsed)
                } else {
                    None
                }
            });
        if let Some(x) = pp_tps {
            pp_vals.push(x);
        }
        if let Some(x) = tg_tps {
            tg_vals.push(x);
        }
        run_results.push(json!({
            "run": i + 1,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "elapsed_s": (elapsed * 1000.0).round() / 1000.0,
            "pp_tok_s": pp_tps.map(|x| (x * 100.0).round() / 100.0),
            "tg_tok_s": tg_tps.map(|x| (x * 100.0).round() / 100.0),
        }));
    }

    let median = |mut xs: Vec<f64>| -> Option<f64> {
        if xs.is_empty() {
            return None;
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let m = xs[xs.len() / 2];
        Some((m * 100.0).round() / 100.0)
    };
    let cfg = crate::config::CobaltServerConfig::load().ok();
    let extra_args = cfg
        .as_ref()
        .and_then(|c| c.models.get(&model_id))
        .map_or_default(|m| m.extra_args.clone());

    Ok(json!({
        "model": model_id,
        "engine": engine,
        "vram_used_mib": vram_used_mib,
        "extra_args": extra_args,
        "bench_params": {
            "prompt_tokens": prompt_tokens,
            "max_tokens": max_tokens,
            "runs": runs.max(1),
            "effort": effort,
        },
        "median_pp_tok_s": median(pp_vals),
        "median_tg_tok_s": median(tg_vals),
        "runs": run_results,
    }))
}

/// POST /api/v1/cobalt/modelconfig and return the JSON response (errors on HTTP failure).
async fn post_modelconfig(
    client: &reqwest::Client,
    base: &str,
    api_key: Option<&str>,
    payload: &Value,
) -> Result<Value> {
    let resp = with_auth(
        client.post(format!("{base}/api/v1/cobalt/modelconfig")),
        api_key,
    )
    .json(payload)
    .send()
    .await
    .with_context(|| format!("Failed to reach Cobalt Server at {base}"))?;
    let status = resp.status();
    let v: Value = resp.json().await.unwrap_or_else(|_| json!({}));
    if !status.is_success() {
        bail!("modelconfig failed (HTTP {}): {}", status.as_u16(), v);
    }
    Ok(v)
}

/// Parse a sweep variant string into a modelconfig payload fragment.
pub(crate) fn parse_variant(spec: &str) -> Result<Value> {
    let mut out = serde_json::Map::new();
    let mut args: Vec<String> = Vec::new();
    for tok in spec.split_whitespace() {
        if let Some(kv) = tok.strip_prefix('@') {
            let (k, v) = kv
                .split_once('=')
                .with_context(|| format!("Invalid variant setting '{tok}', expected @key=value"))?;
            match k.to_ascii_lowercase().as_str() {
                "ctx" => {
                    out.insert(
                        "ctx_size".into(),
                        json!(v
                            .parse::<u32>()
                            .with_context(|| format!("bad @ctx '{v}'"))?),
                    );
                }
                "kv" | "kv-cache" => {
                    out.insert("kv_cache_type".into(), serde_json::to_value(parse_kv(v)?)?);
                }
                "ngl" => {
                    out.insert("n_gpu_layers".into(), json!(v));
                }
                "threads" => {
                    out.insert(
                        "threads".into(),
                        json!(v
                            .parse::<u32>()
                            .with_context(|| format!("bad @threads '{v}'"))?),
                    );
                }
                "kv-offload" | "kv_offload" => {
                    out.insert(
                        "kv_offload_ram".into(),
                        json!(matches!(
                            v.to_ascii_lowercase().as_str(),
                            "1" | "true" | "on" | "yes"
                        )),
                    );
                }
                "ngram" => {
                    out.insert(
                        "ngram_storage".into(),
                        serde_json::to_value(parse_ngram(v)?)?,
                    );
                }
                "engine" => {
                    let e = EngineKind::from_str_loose(v)
                        .with_context(|| format!("Unknown engine '{v}'"))?;
                    out.insert("engine".into(), serde_json::to_value(e)?);
                }
                other => bail!("Unknown variant setting '@{other}'"),
            }
        } else {
            args.push(tok.to_string());
        }
    }
    out.insert("extra_args".into(), json!(args));
    Ok(Value::Object(out))
}

/// RFC 3339 UTC timestamp (no chrono dependency).
fn chrono_like_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX));
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Howard Hinnant's civil_from_days
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

fn slugify(s: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            dash = false;
        } else if !dash && !out.is_empty() {
            out.push('-');
            dash = true;
        }
    }
    out.trim_end_matches('-').to_string()
}

/// Stable directory slug for a hardware setup, e.g. `2x-tesla-p100-pcie-16gb` or `cpu-xeon-e5-2680-v4`.
pub(crate) fn hardware_slug(hw: &crate::hwdb::HardwareProfile) -> String {
    if hw.gpu_names.is_empty() {
        let cpu = hw
            .cpu_model
            .replace("(R)", "")
            .replace("(TM)", "")
            .replace("CPU", "");
        return format!("cpu-{}", slugify(&cpu));
    }
    let first = hw.gpu_names[0].replace("NVIDIA", "");
    let n = hw
        .gpu_names
        .iter()
        .filter(|g| **g == hw.gpu_names[0])
        .count();
    if n == hw.gpu_names.len() {
        format!("{}x-{}", n, slugify(&first))
    } else {
        let mut parts: Vec<String> = hw
            .gpu_names
            .iter()
            .map(|g| slugify(&g.replace("NVIDIA", "")))
            .collect();
        parts.dedup();
        format!("mixed-{}", parts.join("+"))
    }
}

fn score(v: &Value, objective: &str) -> Option<f64> {
    let pp = v.get("median_pp_tok_s").and_then(Value::as_f64);
    let tg = v.get("median_tg_tok_s").and_then(Value::as_f64);
    match objective {
        "tg" => tg,
        "pp" => pp,
        _ => match (pp, tg) {
            (Some(p), Some(t)) if p > 0.0 && t > 0.0 => Some((p * t).sqrt()),
            _ => tg.or(pp),
        },
    }
}

fn emit_line(val: &Value, out: &mut Option<std::fs::File>) {
    use std::io::Write;
    let line = serde_json::to_string(val).unwrap_or_default();
    println!("{line}");
    if let Some(f) = out.as_mut() {
        let _unused = writeln!(f, "{line}");
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "central CLI subcommand dispatcher for cobalt ctl"
)]
pub(crate) async fn run_ctl(mut args: CtlArgs, default_llm_port: u16) -> Result<()> {
    if args.api_key.is_none() {
        args.api_key = std::env::var("COBALT_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty());
    }
    let api_key = args.api_key.as_deref();
    let cat = EngineCategory::from_str_loose(&args.category).unwrap_or(EngineCategory::Llm);
    let base = args.url.map_or_else(
        || {
            let port = if cat == EngineCategory::Llm {
                default_llm_port
            } else {
                cat.default_port()
            };
            format!("http://127.0.0.1:{port}")
        },
        |u| u.trim_end_matches('/').to_string(),
    );

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(300))
        .build()?;

    let send_get = |url: &str| with_auth(client.get(url), api_key).send();

    match args.command {
        CtlCommand::Status => {
            let v: Value = send_get(&format!("{base}/api/v1/cobalt/status"))
                .await
                .with_context(|| format!("Failed to reach Cobalt Server at {base}"))?
                .json()
                .await?;
            print_json(&v, args.compact);
        }
        CtlCommand::Health => {
            let resp = send_get(&format!("{base}/health"))
                .await
                .with_context(|| format!("Failed to reach Cobalt Server at {base}"))?;
            let status = resp.status().as_u16();
            let text = resp.text().await.unwrap_or_default();
            let body: Value =
                serde_json::from_str(&text).unwrap_or_else(|_| json!({ "raw": text }));
            print_json(
                &json!({ "http_status": status, "health": body }),
                args.compact,
            );
            if status >= 400 {
                anyhow::bail!("Health check failed with HTTP {status}");
            }
        }
        CtlCommand::Models => {
            let v: Value = send_get(&format!("{base}/api/v1/cobalt/models"))
                .await
                .with_context(|| format!("Failed to reach Cobalt Server at {base}"))?
                .json()
                .await?;
            print_json(&v, args.compact);
        }
        CtlCommand::Load {
            model_id,
            engine,
            wait,
        } => {
            let eng = match engine {
                Some(ref s) => Some(
                    EngineKind::from_str_loose(s)
                        .with_context(|| format!("Unknown engine '{s}'"))?,
                ),
                None => None,
            };
            let payload = json!({
                "id": model_id,
                "engine": eng,
                "wait_healthy": wait,
            });
            let resp = with_auth(client.post(format!("{base}/api/v1/cobalt/switch")), api_key)
                .json(&payload)
                .send()
                .await?;
            let ok = resp.status().is_success();
            let v: Value = resp.json().await.unwrap_or_else(|_| json!({}));
            print_json(&v, args.compact);
            if !ok {
                anyhow::bail!("Failed to switch model");
            }
        }
        CtlCommand::Stop { all, target } => {
            let cat_val = if all { Some("all".to_string()) } else { target };
            let payload = json!({ "category": cat_val });
            let v: Value = with_auth(client.post(format!("{base}/api/v1/cobalt/stop")), api_key)
                .json(&payload)
                .send()
                .await?
                .json()
                .await?;
            print_json(&v, args.compact);
        }
        CtlCommand::GetConfig { model_id } => {
            let v: Value = send_get(&format!("{base}/api/v1/cobalt/models"))
                .await?
                .json()
                .await?;
            let found = v.get("models").and_then(|m| m.as_array()).and_then(|arr| {
                arr.iter().find(|item| {
                    item.get("id")
                        .and_then(|s| s.as_str())
                        .is_some_and(|s| s.eq_ignore_ascii_case(&model_id))
                })
            });
            if let Some(m) = found {
                print_json(m.get("config").unwrap_or(m), args.compact);
            } else {
                // Fallback to saved config.toml
                let cfg = crate::config::CobaltServerConfig::load()?;
                if let Some(saved) = cfg.models.get(&model_id) {
                    print_json(&serde_json::to_value(saved)?, args.compact);
                } else {
                    bail!("Model '{model_id}' not found");
                }
            }
        }
        CtlCommand::SetFlags {
            model_id,
            engine,
            ctx,
            kv_cache,
            kv_offload_ram,
            ngl,
            ngram,
            loops,
            effort,
            threads,
            set_args,
            add_args,
            remove_args,
            clear_args,
            loras,
            clear_loras,
            reload,
            wait,
        } => {
            let eng = match engine {
                Some(ref s) => Some(
                    EngineKind::from_str_loose(s)
                        .with_context(|| format!("Unknown engine '{s}'"))?,
                ),
                None => None,
            };
            let kv = match kv_cache {
                Some(ref s) => Some(parse_kv(s)?),
                None => None,
            };
            let ng = match ngram {
                Some(ref s) => Some(parse_ngram(s)?),
                None => None,
            };
            let extra_args: Option<Vec<String>> =
                set_args.map(|s| s.split_whitespace().map(ToString::to_string).collect());
            let payload = json!({
                "id": model_id,
                "engine": eng,
                "ctx_size": ctx,
                "kv_cache_type": kv,
                "kv_offload_ram": kv_offload_ram,
                "n_gpu_layers": ngl,
                "ngram_storage": ng,
                "loop_count": loops,
                "reasoning_effort": effort,
                "threads": threads,
                "extra_args": extra_args,
                "add_args": if add_args.is_empty() { None } else { Some(add_args) },
                "remove_args": if remove_args.is_empty() { None } else { Some(remove_args) },
                "clear_extra_args": clear_args,
                "lora_adapters": if loras.is_empty() { None } else { Some(loras) },
                "clear_lora_adapters": clear_loras,
                "reload": reload || wait,
                "wait_healthy": wait,
            });
            let resp = with_auth(
                client.post(format!("{base}/api/v1/cobalt/modelconfig")),
                api_key,
            )
            .json(&payload)
            .send()
            .await?;
            let ok = resp.status().is_success();
            let v: Value = resp.json().await.unwrap_or_else(|_| json!({}));
            print_json(&v, args.compact);
            if !ok || v.get("reload_error").is_some_and(|e| !e.is_null()) {
                anyhow::bail!("Model config update or reload failed");
            }
        }
        CtlCommand::Logs { lines, filter } => {
            let mut v: Value = send_get(&format!("{base}/api/v1/cobalt/logs?lines={lines}"))
                .await?
                .json()
                .await?;
            if let Some(ref flt) = filter {
                let needle = flt.to_ascii_lowercase();
                if let Some(arr) = v.get("logs").and_then(|l| l.as_array()).cloned() {
                    let filtered: Vec<Value> = arr
                        .into_iter()
                        .filter(|l| {
                            l.as_str()
                                .is_some_and(|s| s.to_ascii_lowercase().contains(&needle))
                        })
                        .collect();
                    v["logs"] = Value::Array(filtered);
                    v["filter"] = Value::String(flt.clone());
                }
            }
            print_json(&v, args.compact);
        }
        CtlCommand::Errors { limit } => {
            let v: Value = send_get(&format!("{base}/api/v1/cobalt/errors?limit={limit}"))
                .await?
                .json()
                .await?;
            print_json(&v, args.compact);
        }
        CtlCommand::ClearContext => {
            let v: Value = with_auth(client.post(format!("{base}/v1/context/clear")), api_key)
                .send()
                .await?
                .json()
                .await?;
            print_json(&v, args.compact);
        }
        CtlCommand::Chat {
            prompt,
            model,
            max_tokens,
            effort,
            temperature,
        } => {
            let model_id = if let Some(m) = model {
                m
            } else {
                let st: Value = send_get(&format!("{base}/api/v1/cobalt/status"))
                    .await?
                    .json()
                    .await?;
                st.pointer("/backend/model_id")
                    .and_then(|s| s.as_str())
                    .unwrap_or("default")
                    .to_string()
            };
            let mut payload = json!({
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            });
            if let Some(eff) = effort {
                payload["reasoning_effort"] = Value::String(eff);
            }
            let t0 = Instant::now();
            let resp = with_auth(client.post(format!("{base}/v1/chat/completions")), api_key)
                .json(&payload)
                .send()
                .await?;
            let status = resp.status().as_u16();
            let v: Value = resp.json().await.unwrap_or_else(|_| json!({}));
            let out = json!({
                "http_status": status,
                "elapsed_ms": u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX),
                "message": v.pointer("/choices/0/message"),
                "usage": v.get("usage"),
                "timings": v.get("timings"),
                "error": v.get("error"),
            });
            print_json(&out, args.compact);
            if status >= 400 {
                anyhow::bail!("Chat request failed with HTTP {status}");
            }
        }
        CtlCommand::Bench {
            model,
            prompt_tokens,
            max_tokens,
            runs,
            effort,
            timeout,
        } => {
            let v = run_bench(
                &base,
                api_key,
                model,
                prompt_tokens,
                max_tokens,
                runs,
                &effort,
                timeout,
            )
            .await?;
            print_json(&v, args.compact);
        }
        CtlCommand::Watch {
            interval_ms,
            logs,
            duration,
        } => {
            let started = Instant::now();
            let mut seen_errors: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            let mut prev_logs: Vec<String> = Vec::new();
            let mut first = true;
            let mut none: Option<std::fs::File> = None;
            emit_line(
                &json!({"type": "watch_started", "url": base, "logs": logs}),
                &mut none,
            );
            loop {
                if let Some(d) = duration {
                    if started.elapsed().as_secs() >= d {
                        break;
                    }
                }
                match send_get(&format!("{base}/api/v1/cobalt/errors?limit=200")).await {
                    Ok(resp) => {
                        let v: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                        if let Some(arr) = v.get("errors").and_then(|e| e.as_array()) {
                            for e in arr {
                                let key = serde_json::to_string(e).unwrap_or_default();
                                if seen_errors.insert(key) && !first {
                                    emit_line(&json!({"type": "error", "error": e}), &mut none);
                                }
                            }
                        }
                    }
                    Err(e) => emit_line(
                        &json!({"type": "unreachable", "error": e.to_string()}),
                        &mut none,
                    ),
                }
                if logs {
                    if let Ok(resp) =
                        send_get(&format!("{base}/api/v1/cobalt/logs?lines=500")).await
                    {
                        let v: Value = resp.json().await.unwrap_or_else(|_| json!({}));
                        let cur: Vec<String> = v
                            .get("logs")
                            .and_then(|l| l.as_array())
                            .map_or_default(|a| {
                                a.iter()
                                    .filter_map(|s| s.as_str().map(String::from))
                                    .collect()
                            });
                        // Find the overlap between the tail of prev and the head of cur.
                        let mut overlap = 0;
                        for ov in (0..=prev_logs.len().min(cur.len())).rev() {
                            if prev_logs[prev_logs.len() - ov..] == cur[..ov] {
                                overlap = ov;
                                break;
                            }
                        }
                        if !first {
                            for line in &cur[overlap..] {
                                emit_line(&json!({"type": "log", "line": line}), &mut none);
                            }
                        }
                        prev_logs = cur;
                    }
                }
                first = false;
                tokio::select! {
                    () = tokio::time::sleep(Duration::from_millis(interval_ms.max(100))) => {},
                    _ = tokio::signal::ctrl_c() => break,
                }
            }
        }
        CtlCommand::Sweep {
            model,
            mut variants,
            variants_file,
            no_baseline,
            objective,
            apply_best,
            out,
            prompt_tokens,
            max_tokens,
            runs,
            effort,
            timeout,
        } => {
            if let Some(path) = variants_file {
                let text = std::fs::read_to_string(&path)
                    .with_context(|| format!("Failed to read {}", path.display()))?;
                for line in text.lines() {
                    let t = line.trim();
                    if !t.is_empty() && !t.starts_with('#') {
                        variants.push(t.to_string());
                    }
                }
            }
            if variants.is_empty() && no_baseline {
                bail!("No variants given. Use --variant \"<args>\" (repeatable) or --variants-file <path>");
            }
            let objective = objective.to_ascii_lowercase();
            let mut out_file = match out {
                Some(p) => Some(
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&p)
                        .with_context(|| format!("Failed to open {}", p.display()))?,
                ),
                None => None,
            };

            // Snapshot the original flags (POST with only the id is a no-op read of the saved config).
            let snap = post_modelconfig(&client, &base, api_key, &json!({ "id": model })).await?;
            let orig = snap.get("model").cloned().unwrap_or_else(|| json!({}));
            let orig_threads = snap.get("threads").cloned().unwrap_or(Value::Null);
            let restore_payload = json!({
                "id": model,
                "extra_args": orig.get("extra_args").cloned().unwrap_or(json!([])),
                "ctx_size": orig.get("ctx_size"),
                "kv_cache_type": orig.get("kv_cache_type"),
                "kv_offload_ram": orig.get("kv_offload_ram"),
                "n_gpu_layers": orig.get("n_gpu_layers"),
                "ngram_storage": orig.get("ngram_storage"),
                "engine": orig.get("engine"),
                "threads": orig_threads,
            });
            let baseline_spec = orig
                .get("extra_args")
                .and_then(|a| a.as_array())
                .map_or_default(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                });

            let mut plan: Vec<(String, Value)> = Vec::new();
            if !no_baseline {
                plan.push(("baseline".to_string(), restore_payload.clone()));
            }
            for (i, spec) in variants.iter().enumerate() {
                let mut p = parse_variant(spec)?;
                p["id"] = json!(model);
                plan.push((format!("v{}: {}", i + 1, spec), p));
            }

            emit_line(
                &json!({
                    "type": "sweep_started",
                    "model": model,
                    "objective": objective,
                    "variants": plan.len(),
                    "baseline_args": baseline_spec,
                    "original": restore_payload,
                }),
                &mut out_file,
            );

            let mut best: Option<(f64, String, Value, Value)> = None;
            for (label, payload) in &plan {
                let mut p = payload.clone();
                p["reload"] = json!(true);
                p["wait_healthy"] = json!(true);
                let t0 = Instant::now();
                let applied = post_modelconfig(&client, &base, api_key, &p).await;
                let load_s = (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0;
                let reload_err = match &applied {
                    Ok(v) => v
                        .get("reload_error")
                        .and_then(|e| e.as_str())
                        .map(String::from),
                    Err(e) => Some(e.to_string()),
                };
                if let Some(err) = reload_err {
                    let recent_errors: Value =
                        match send_get(&format!("{base}/api/v1/cobalt/errors?limit=5")).await {
                            Ok(r) => r
                                .json::<Value>()
                                .await
                                .ok()
                                .and_then(|v| v.get("errors").cloned())
                                .unwrap_or(Value::Null),
                            Err(_) => Value::Null,
                        };
                    let log_tail: Value =
                        match send_get(&format!("{base}/api/v1/cobalt/logs?lines=25")).await {
                            Ok(r) => r
                                .json::<Value>()
                                .await
                                .ok()
                                .and_then(|v| v.get("logs").cloned())
                                .unwrap_or(Value::Null),
                            Err(_) => Value::Null,
                        };
                    emit_line(
                        &json!({
                            "type": "variant_result",
                            "variant": label,
                            "status": "load_failed",
                            "load_s": load_s,
                            "error": err,
                            "recent_errors": recent_errors,
                            "log_tail": log_tail,
                            "applied": payload,
                        }),
                        &mut out_file,
                    );
                    continue;
                }
                match run_bench(
                    &base,
                    api_key,
                    Some(model.clone()),
                    prompt_tokens,
                    max_tokens,
                    runs,
                    &effort,
                    timeout,
                )
                .await
                {
                    Ok(b) => {
                        let s = score(&b, &objective);
                        emit_line(
                            &json!({
                                "type": "variant_result",
                                "variant": label,
                                "status": "ok",
                                "load_s": load_s,
                                "score": s.map(|x| (x * 100.0).round() / 100.0),
                                "median_pp_tok_s": b.get("median_pp_tok_s"),
                                "median_tg_tok_s": b.get("median_tg_tok_s"),
                                "vram_used_mib": b.get("vram_used_mib"),
                                "applied": payload,
                                "bench": b,
                            }),
                            &mut out_file,
                        );
                        if let Some(sc) = s {
                            if best.as_ref().is_none_or(|(bs, ..)| sc > *bs) {
                                best = Some((sc, label.clone(), payload.clone(), b));
                            }
                        }
                    }
                    Err(e) => {
                        emit_line(
                            &json!({
                                "type": "variant_result",
                                "variant": label,
                                "status": "bench_failed",
                                "load_s": load_s,
                                "error": e.to_string(),
                                "applied": payload,
                            }),
                            &mut out_file,
                        );
                    }
                }
            }

            // Leave the server in a known state: winner (if --apply-best) or the original flags.
            let final_payload = match (&best, apply_best) {
                (Some((_, _, p, _)), true) => p.clone(),
                _ => restore_payload.clone(),
            };
            let mut fp = final_payload.clone();
            fp["reload"] = json!(true);
            fp["wait_healthy"] = json!(true);
            let final_res = post_modelconfig(&client, &base, api_key, &fp).await;
            emit_line(
                &json!({
                    "type": "sweep_finished",
                    "objective": objective,
                    "best_variant": best.as_ref().map(|b| b.1.clone()),
                    "best_score": best.as_ref().map(|b| (b.0 * 100.0).round() / 100.0),
                    "best_applied": best.as_ref().map(|b| b.2.clone()),
                    "best_bench": best.as_ref().map(|b| b.3.clone()),
                    "left_applied": if apply_best && best.is_some() { "best" } else { "original" },
                    "final_reload_error": match final_res {
                        Ok(v) => v.get("reload_error").cloned().unwrap_or(Value::Null),
                        Err(e) => json!(e.to_string()),
                    },
                }),
                &mut out_file,
            );
        }
        CtlCommand::Hw => {
            let hw = crate::hwdb::load_or_scan_hardware();
            let mut v = serde_json::to_value(&hw)?;
            v["hardware_slug"] = json!(hardware_slug(&hw));
            print_json(&v, args.compact);
        }
        CtlCommand::Profile {
            model,
            bench_file,
            out_dir,
            stdout,
            contributor,
            agent,
            notes,
            prompt_tokens,
            max_tokens,
            runs,
        } => {
            let st: Value = send_get(&format!("{base}/api/v1/cobalt/status"))
                .await
                .with_context(|| format!("Failed to reach Cobalt Server at {base}"))?
                .json()
                .await?;
            let model_id = match model {
                Some(m) => m,
                None => st
                    .pointer("/backend/model_id")
                    .and_then(|s| s.as_str())
                    .map(String::from)
                    .context("No model running in this slot; pass --model <id>")?,
            };
            let bench = match bench_file {
                Some(p) => serde_json::from_str::<Value>(
                    &std::fs::read_to_string(&p)
                        .with_context(|| format!("Failed to read {}", p.display()))?,
                )?,
                None => {
                    run_bench(
                        &base,
                        api_key,
                        Some(model_id.clone()),
                        prompt_tokens,
                        max_tokens,
                        runs,
                        "off",
                        300,
                    )
                    .await?
                }
            };
            let snap =
                post_modelconfig(&client, &base, api_key, &json!({ "id": model_id })).await?;
            let m = snap.get("model").cloned().unwrap_or_else(|| json!({}));
            let hw = crate::hwdb::load_or_scan_hardware();
            let engine = m
                .get("engine")
                .and_then(|e| e.as_str())
                .map(String::from)
                .or_else(|| {
                    st.pointer("/backend/engine")
                        .and_then(|e| e.as_str())
                        .map(String::from)
                })
                .unwrap_or_else(|| "unknown".into());
            let model_file = m.get("model_file").and_then(|f| f.as_str()).unwrap_or("");
            let file_name = std::path::Path::new(model_file)
                .file_name()
                .map_or_default(|s| s.to_string_lossy().to_string());
            let size_bytes = std::fs::metadata(model_file).map(|md| md.len()).ok();
            let loras: Vec<String> = m
                .get("lora_adapters")
                .and_then(|a| a.as_array())
                .map_or_default(|a| {
                    a.iter()
                        .filter_map(|p| p.as_str())
                        .filter_map(|p| {
                            std::path::Path::new(p)
                                .file_name()
                                .map(|s| s.to_string_lossy().to_string())
                        })
                        .collect()
                });
            let hw_slug = hardware_slug(&hw);
            let profile = json!({
                "schema": "cobalt-tuning-profile/v1",
                "created": chrono_like_now(),
                "cobalt_server_version": st.get("version"),
                "contributor": contributor,
                "agent": agent,
                "hardware_slug": hw_slug,
                "hardware": hw,
                "engine": engine,
                "model": {
                    "id": model_id,
                    "file_name": file_name,
                    "size_bytes": size_bytes,
                    "lora_adapters": loras,
                },
                "flags": {
                    "ctx_size": m.get("ctx_size"),
                    "kv_cache_type": m.get("kv_cache_type"),
                    "kv_offload_ram": m.get("kv_offload_ram"),
                    "n_gpu_layers": m.get("n_gpu_layers"),
                    "ngram_storage": m.get("ngram_storage"),
                    "threads": snap.get("threads"),
                    "extra_args": m.get("extra_args").cloned().unwrap_or(json!([])),
                },
                "results": {
                    "median_pp_tok_s": bench.get("median_pp_tok_s"),
                    "median_tg_tok_s": bench.get("median_tg_tok_s"),
                    "vram_used_mib": bench.get("vram_used_mib"),
                    "bench_params": bench.get("bench_params"),
                    "runs": bench.get("runs"),
                },
                "notes": notes,
            });
            if stdout {
                print_json(&profile, args.compact);
            } else {
                let dir = out_dir
                    .unwrap_or_else(|| PathBuf::from("tuning/profiles"))
                    .join(&hw_slug)
                    .join(slugify(&engine));
                std::fs::create_dir_all(&dir)?;
                let path = dir.join(format!("{}.json", slugify(&model_id)));
                std::fs::write(&path, serde_json::to_string_pretty(&profile)? + "\n")?;
                print_json(
                    &json!({ "written": path.display().to_string(), "profile": profile }),
                    args.compact,
                );
            }
        }
        CtlCommand::ApplyProfile {
            file,
            model,
            reload,
            wait,
        } => {
            let prof: Value = serde_json::from_str(
                &std::fs::read_to_string(&file)
                    .with_context(|| format!("Failed to read {}", file.display()))?,
            )?;
            if prof.get("schema").and_then(|s| s.as_str()) != Some("cobalt-tuning-profile/v1") {
                bail!("{} is not a cobalt-tuning-profile/v1 file", file.display());
            }
            let model_id = model
                .or_else(|| {
                    prof.pointer("/model/id")
                        .and_then(|s| s.as_str())
                        .map(String::from)
                })
                .context("Profile has no model.id; pass --model <id>")?;
            let flags = prof.get("flags").cloned().unwrap_or_else(|| json!({}));
            let hw = crate::hwdb::load_or_scan_hardware();
            let local_slug = hardware_slug(&hw);
            let prof_slug = prof
                .get("hardware_slug")
                .and_then(|s| s.as_str())
                .unwrap_or("");
            let payload = json!({
                "id": model_id,
                "engine": prof.get("engine").filter(|e| e.as_str() != Some("unknown")),
                "ctx_size": flags.get("ctx_size"),
                "kv_cache_type": flags.get("kv_cache_type"),
                "kv_offload_ram": flags.get("kv_offload_ram"),
                "n_gpu_layers": flags.get("n_gpu_layers"),
                "ngram_storage": flags.get("ngram_storage"),
                "threads": flags.get("threads"),
                "extra_args": flags.get("extra_args").cloned().unwrap_or(json!([])),
                "reload": reload || wait,
                "wait_healthy": wait,
            });
            let v = post_modelconfig(&client, &base, api_key, &payload).await?;
            print_json(
                &json!({
                    "applied_to": model_id,
                    "profile": file.display().to_string(),
                    "hardware_match": local_slug == prof_slug,
                    "local_hardware_slug": local_slug,
                    "profile_hardware_slug": prof_slug,
                    "result": v,
                }),
                args.compact,
            );
            if v.get("reload_error").is_some_and(|e| !e.is_null()) {
                anyhow::bail!("Profile applied with reload error");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_variant_mixes_args_and_settings() {
        let v =
            parse_variant("-fa on -b 2048 @kv=q8 @ctx=16384 @ngl=999 @threads=14 @kv-offload=true")
                .unwrap();
        assert_eq!(v["extra_args"], json!(["-fa", "on", "-b", "2048"]));
        assert_eq!(v["kv_cache_type"], json!("q8"));
        assert_eq!(v["ctx_size"], json!(16384));
        assert_eq!(v["n_gpu_layers"], json!("999"));
        assert_eq!(v["threads"], json!(14));
        assert_eq!(v["kv_offload_ram"], json!(true));
        assert!(parse_variant("@bogus=1").is_err());
        assert!(parse_variant("@kv=q3").is_err());
    }

    #[test]
    fn hardware_slug_is_stable() {
        let mut hw = crate::hwdb::scan_hardware();
        hw.gpu_names = vec!["Tesla P100-PCIE-16GB".into(), "Tesla P100-PCIE-16GB".into()];
        assert_eq!(hardware_slug(&hw), "2x-tesla-p100-pcie-16gb");
        hw.gpu_names = vec!["NVIDIA GeForce RTX 3090".into()];
        assert_eq!(hardware_slug(&hw), "1x-geforce-rtx-3090");
        hw.gpu_names.clear();
        hw.cpu_model = "Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz".into();
        assert_eq!(hardware_slug(&hw), "cpu-intel-xeon-e5-2680-v4-2-40ghz");
    }

    #[test]
    fn timestamp_format() {
        let t = chrono_like_now();
        assert_eq!(t.len(), 20);
        assert!(t.ends_with('Z') && t.as_bytes()[10] == b'T');
    }
}
