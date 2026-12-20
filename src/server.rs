//! HTTP and WebSocket transports share a single FIFO. Engine and GPU
//! resources stay on the creating thread. A client only owns its current
//! phrase and releases the worker before encoding and network I/O.
use crate::stream;
use anyhow::{bail, ensure, Context, Result};
use irodori::{
    audio,
    engine::{devices, Engine, Reference, Request},
};
use iro_weights::lora::load_lora_deltas;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        mpsc::{self, SyncSender},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
use tiny_http::{Header, Request as Http, Response, Server};

const MODEL: &str = "irodori-tts-v5-small";
const LEGACY: &str = "qwen3-tts-1.7b";
const SPEECH: &str = "/v1/audio/speech";
const NATIVE: &str = "/v1/irodori/synthesize";
const MAX_QUEUE: usize = 16;
const MAX_CLIENTS: usize = 64;
const TIMEOUT: Duration = Duration::from_secs(120);

struct Clip {
    samples: Vec<f32>,
    stats: Value,
}

enum JobKind {
    Synth(Request),
    SwitchLora { id: String, dir: PathBuf },
    UnloadLora,
}

enum JobReply {
    Clip(Clip),
    Control(Value),
}

struct Job {
    kind: JobKind,
    entered: Instant,
    admitted: mpsc::Sender<()>,
    reply: mpsc::Sender<Result<JobReply>>,
}

/// Read scale = lora_alpha / r from `<dir>/adapter_config.json`.
fn read_lora_scale(dir: &Path) -> Result<f32> {
    let cfg_path = dir.join("adapter_config.json");
    let bytes = fs::read(&cfg_path).map_err(|e| anyhow::anyhow!("read {}: {e}", cfg_path.display()))?;
    let cfg: Value = serde_json::from_slice(&bytes)
        .map_err(|e| anyhow::anyhow!("parse {}: {e}", cfg_path.display()))?;
    let r = cfg
        .get("r")
        .and_then(Value::as_f64)
        .ok_or_else(|| anyhow::anyhow!("adapter_config.json missing numeric r"))?;
    let alpha = cfg
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .ok_or_else(|| anyhow::anyhow!("adapter_config.json missing numeric lora_alpha"))?;
    ensure!(r > 0.0, "adapter_config.json r must be > 0");
    Ok((alpha / r) as f32)
}

struct Download {
    id: String,
    time: Instant,
    bytes: Vec<u8>,
}

#[derive(Clone, Copy, serde::Serialize)]
struct Record {
    id: u64,
    at_ms: u64,
    ok: bool,
    samples: u64,
    total_ms: f64,
    sample_ms: f64,
    decode_ms: f64,
    reference_hit: bool,
}

struct Snapshot {
    info: Value,
    finished: u64,
    failed: u64,
    history: VecDeque<Record>,
}

impl Snapshot {
    fn finish(&mut self, info: Value, ok: bool, at_ms: u64) {
        self.finished += 1;
        self.failed += u64::from(!ok);
        let last = if ok { &info["last"] } else { &Value::Null };
        if self.history.len() == 256 {
            self.history.pop_front();
        }
        self.history.push_back(Record {
            id: self.finished,
            at_ms,
            ok,
            samples: last["samples"].as_u64().unwrap_or_default(),
            total_ms: last["total_ms"].as_f64().unwrap_or_default(),
            sample_ms: last["sample_ms"].as_f64().unwrap_or_default(),
            decode_ms: last["decode_ms"].as_f64().unwrap_or_default(),
            reference_hit: last["reference_hit"].as_bool().unwrap_or_default(),
        });
        self.info = info;
    }
}

struct State {
    timeout: Duration,
    defaults: Value,
    jobs: SyncSender<Job>,
    stop: AtomicBool,
    running: AtomicBool,
    pending: AtomicUsize,
    started: Instant,
    session: u64,
    clients: AtomicUsize,
    info: Mutex<Snapshot>,
    devices: Value,
    voice_dir: String,
    default_voice: String,
    audio: Value,
    restart: AtomicBool,
    default_ref: Mutex<Option<Reference>>,
    files: Mutex<VecDeque<Download>>,
    active_lora: Mutex<Option<String>>,
    lora_root: Option<PathBuf>,
}

impl State {
    fn render(&self, request: &Request, text: &str) -> Result<Clip> {
        match self.submit(JobKind::Synth({
            let mut request = request.clone();
            request.text = text.to_owned();
            request
        }))? {
            JobReply::Clip(clip) => Ok(clip),
            JobReply::Control(_) => bail!("Unexpected control reply"),
        }
    }

    /// Queue a job, wait for admission, then block for the worker's reply.
    fn submit(&self, kind: JobKind) -> Result<JobReply> {
        ensure!(!self.stop.load(SeqCst), "Service shutting down");
        let (reply, rx) = mpsc::channel();
        let (admitted, admission) = mpsc::channel();
        let job = Job {
            kind,
            entered: Instant::now(),
            admitted,
            reply,
        };
        self.pending.fetch_add(1, SeqCst);
        if self.jobs.try_send(job).is_err() {
            self.pending.fetch_sub(1, SeqCst);
            bail!("Inference queue full");
        }
        match admission.recv_timeout(self.timeout) {
            Ok(()) => {
                rx.recv().context("Inference worker stopped")?
            }
            Err(mpsc::RecvTimeoutError::Timeout) => bail!("Inference queue timeout"),
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("Inference worker stopped"),
        }
    }

    fn switch_lora(&self, body: &Value) -> Result<Value> {
        let id = body["lora_id"].as_str().filter(|s| !s.is_empty());
        let adapter = body["lora_adapter"].as_str().filter(|s| !s.is_empty());
        let (id, dir) = if let Some(id) = id {
            ensure!(
                id.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
                "invalid lora_id"
            );
            let root = self
                .lora_root
                .as_ref()
                .context("lora_root not configured; pass --lora-root or use lora_adapter")?;
            let dir = root.join(id).join("lora");
            ensure!(dir.is_dir(), "lora_id not found: {id}");
            (id.to_string(), dir)
        } else if let Some(adapter) = adapter {
            let path = PathBuf::from(adapter);
            ensure!(
                path.is_dir(),
                "lora_adapter must be a directory: {}",
                path.display()
            );
            let derived = self.lora_root.as_ref().and_then(|root| {
                let rel = path.strip_prefix(root).ok()?;
                let mut parts = rel.components();
                let id = parts.next()?.as_os_str().to_str()?.to_string();
                match parts.next()?.as_os_str().to_str()? {
                    "lora" if parts.next().is_none() => Some(id),
                    _ => None,
                }
            });
            let id = derived.unwrap_or_else(|| path.display().to_string());
            (id, path)
        } else {
            bail!("Expected lora_id or lora_adapter");
        };
        match self.submit(JobKind::SwitchLora { id, dir })? {
            JobReply::Control(v) => Ok(v),
            JobReply::Clip(_) => bail!("Unexpected clip reply"),
        }
    }

    fn unload_lora(&self) -> Result<Value> {
        match self.submit(JobKind::UnloadLora)? {
            JobReply::Control(v) => Ok(v),
            JobReply::Clip(_) => bail!("Unexpected clip reply"),
        }
    }

    fn list_loras(&self) -> Value {
        let active = self.active_lora.lock().unwrap().clone();
        let Some(root) = &self.lora_root else {
            return json!({"active_lora_id": active, "loras": []});
        };
        let mut loras: Vec<(String, Value)> = Vec::new();
        let Ok(entries) = fs::read_dir(root) else {
            return json!({"active_lora_id": active, "loras": []});
        };
        for entry in entries.flatten() {
            let dir = entry.path();
            if !dir.is_dir()
                || !dir.join("voices.json").is_file()
                || !dir.join("lora").join("adapter_model.safetensors").is_file()
            {
                continue;
            }
            let Some(id) = dir.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
                continue;
            };
            let voices = fs::read(dir.join("voices.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                .and_then(|v| {
                    v.as_object()
                        .map(|o| o.keys().cloned().collect::<Vec<_>>())
                })
                .unwrap_or_default();
            let cfg = fs::read(dir.join("lora").join("adapter_config.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<Value>(&b).ok());
            let r = cfg.as_ref().and_then(|c| c.get("r")).and_then(Value::as_f64);
            let alpha = cfg
                .as_ref()
                .and_then(|c| c.get("lora_alpha"))
                .and_then(Value::as_f64);
            let scale = r.filter(|&r| r > 0.0).map(|r| alpha.map(|a| a / r));
            let entry = json!({
                "lora_id": id,
                "adapter_dir": dir.join("lora").display().to_string(),
                "voices": voices,
                "r": r,
                "lora_alpha": alpha,
                "scale": scale.flatten(),
                "active": active.as_deref() == Some(id.as_str()),
            });
            loras.push((id, entry));
        }
        loras.sort_by(|a, b| a.0.cmp(&b.0));
        json!({
            "active_lora_id": active,
            "loras": loras.into_iter().map(|(_, v)| v).collect::<Vec<_>>(),
        })
    }

    fn health(&self) -> Value {
        let snapshot = self.info.lock().unwrap();
        let mut info = snapshot.info.clone();
        let finished = snapshot.finished;
        drop(snapshot);
        // Expose both native stats and the original healthz fields.
        info["info"] = info.clone();
        info["model"] = json!(MODEL);
        info["default_voice"] = Value::Null;
        info["pending"] = json!(self.pending.load(SeqCst));
        info["jobs_finished"] = json!(finished);
        info["inference_busy"] = json!(self.running.load(SeqCst));
        info["capabilities"] =
            json!({"continuous_text_to_audio":true,"streaming_granularity":"phrase"});
        info
    }

    fn store(&self, bytes: Vec<u8>) -> String {
        let id = format!("{:032x}", rand::random::<u128>());
        let mut files = self.files.lock().unwrap();
        files.push_back(Download {
            id: id.clone(),
            time: Instant::now(),
            bytes,
        });
        while files.len() > 32
            || files.iter().map(|f| f.bytes.len()).sum::<usize>() > 128 * 1024 * 1024
        {
            files.pop_front();
        }
        id
    }

    fn download(&self, id: &str) -> Option<Vec<u8>> {
        let mut files = self.files.lock().unwrap();
        files.retain(|f| f.time.elapsed() < Duration::from_secs(300));
        files.iter().find(|f| f.id == id).map(|f| f.bytes.clone())
    }
}

pub fn serve(
    mut e: Engine,
    bind: &str,
    cfg: &Value,
    ipc: bool,
    lora_root: Option<PathBuf>,
) -> Result<bool> {
    let server = Server::http(bind).map_err(anyhow::Error::from_boxed)?;
    let limit = cfg["server"]["max_queue_size"]
        .as_u64()
        .unwrap_or(MAX_QUEUE as u64);
    ensure!((1..=4096).contains(&limit), "invalid queue capacity");
    let (jobs, rx) = mpsc::sync_channel(limit as usize);
    let timeout = Duration::from_secs(
        cfg["server"]["queue_timeout"]
            .as_u64()
            .unwrap_or(TIMEOUT.as_secs()),
    );
    let state = Arc::new(State {
        timeout,
        defaults: cfg["inference"].clone(),
        jobs,
        stop: AtomicBool::new(false),
        running: AtomicBool::new(false),
        pending: AtomicUsize::new(0),
        started: Instant::now(),
        session: rand::random(),
        clients: AtomicUsize::new(0),
        info: Mutex::new(Snapshot {
            info: e.info(),
            finished: 0,
            failed: 0,
            history: VecDeque::with_capacity(256),
        }),
        devices: devices(),
        voice_dir: cfg["voices"]["directory"]
            .as_str()
            .unwrap_or("voices")
            .into(),
        default_voice: cfg["voices"]["default_voice"]
            .as_str()
            .unwrap_or("default")
            .into(),
        audio: cfg["audio"].clone(),
        restart: AtomicBool::new(false),
        default_ref: Mutex::new(None),
        files: Mutex::new(VecDeque::new()),
        active_lora: Mutex::new(None),
        lora_root,
    });
    if ipc {
        let shared = state.clone();
        let address = server.server_addr().to_string();
        thread::Builder::new()
            .name("irodori-ipc".into())
            .spawn(move || {
                let _ = monitor_pipe(&shared, &address);
                // The owning monitor closed its stdin pipe, including on terminal loss.
                shared.stop.store(true, SeqCst);
            })?;
    } else {
        let ctrl = state.clone();
        ctrlc::set_handler(move || ctrl.stop.store(true, SeqCst))?;
    }
    eprintln!("HTTP listening on http://{}", server.server_addr());
    let accept_state = state.clone();
    let accept = thread::spawn(move || {
        if let Err(e) = listen(server, &accept_state) {
            eprintln!("HTTP listener: {e}");
            accept_state.stop.store(true, SeqCst);
        }
    });

    while !state.stop.load(SeqCst) {
        let Ok(job) = rx.recv_timeout(Duration::from_millis(100)) else {
            continue;
        };
        let waiting = job.entered.elapsed();
        if job.admitted.send(()).is_err() {
            state.pending.fetch_sub(1, SeqCst);
            continue;
        }
        state.running.store(true, SeqCst);
        let result: Result<JobReply> = match job.kind {
            JobKind::Synth(request) => e.synth(&request, None).map(|samples| {
                let mut stats = e.last.clone();
                stats["queue_s"] = json!(waiting.as_secs_f64());
                JobReply::Clip(Clip { samples, stats })
            }),
            JobKind::SwitchLora { id, dir } => {
                let started = Instant::now();
                (|| -> Result<JobReply> {
                    let scale = read_lora_scale(&dir)?;
                    let weights = dir.join("adapter_model.safetensors");
                    let set = load_lora_deltas(&weights, scale)
                        .map_err(|e| anyhow::anyhow!("load {}: {e}", weights.display()))?;
                    let deltas = set.deltas.len();
                    let overrides = set.overrides.len();
                    e.set_lora(set)?;
                    *state.active_lora.lock().unwrap() = Some(id.clone());
                    Ok(JobReply::Control(json!({
                        "active_lora_id": id,
                        "deltas": deltas,
                        "overrides": overrides,
                        "switch_ms": started.elapsed().as_secs_f64() * 1000.0,
                    })))
                })()
            }
            JobKind::UnloadLora => {
                e.clear_lora();
                *state.active_lora.lock().unwrap() = None;
                Ok(JobReply::Control(json!({"active_lora_id": null})))
            }
        };
        let info = e.info();
        state.info.lock().unwrap().finish(
            info,
            result.is_ok(),
            state.started.elapsed().as_millis() as u64,
        );
        state.pending.fetch_sub(1, SeqCst);
        state.running.store(false, SeqCst);
        let _ = job.reply.send(result);
    }
    drop(rx);
    let _ = accept.join();
    // Idle network readers must not hold GPU resources through shutdown.
    let until = Instant::now() + Duration::from_secs(2);
    while state.clients.load(SeqCst) > 0 && Instant::now() < until {
        thread::sleep(Duration::from_millis(20));
    }
    if state.restart.load(SeqCst) {
        if ipc {
            return Ok(true);
        }
        drop(e);
        std::process::Command::new(std::env::current_exe()?)
            .args(std::env::args_os().skip(1))
            .spawn()?;
    }
    Ok(false)
}

fn listen(server: Server, state: &Arc<State>) -> Result<()> {
    while !state.stop.load(SeqCst) {
        let Some(req) = server.recv_timeout(Duration::from_millis(100))? else {
            continue;
        };
        if state.clients.load(SeqCst) >= MAX_CLIENTS {
            let _ = req.respond(Response::empty(429));
            continue;
        }
        state.clients.fetch_add(1, SeqCst);
        let state = state.clone();
        thread::Builder::new()
            .name("irodori-http".into())
            .spawn(move || {
                if let Err(e) = handle(req, &state) {
                    eprintln!("HTTP: {e}");
                }
                state.clients.fetch_sub(1, SeqCst);
            })?;
    }
    Ok(())
}

fn decode(s: &str) -> Result<String> {
    let mut out = vec![];
    let mut bytes = s.bytes();
    while let Some(b) = bytes.next() {
        out.push(match b {
            b'+' => b' ',
            b'%' => {
                let mut nibble = || {
                    bytes
                        .next()
                        .and_then(|x| (x as char).to_digit(16))
                        .context("bad URL encoding")
                };
                (nibble()? * 16 + nibble()?) as u8
            }
            _ => b,
        });
    }
    Ok(String::from_utf8(out)?)
}

fn form(s: &str, out: &mut Value) -> Result<()> {
    for field in s.split('&').filter(|f| !f.is_empty()) {
        let (k, v) = field.split_once('=').unwrap_or((field, ""));
        let key = decode(k)?;
        let text = decode(v)?;
        let value = match key.as_str() {
            "text" | "input" | "model" | "voice" | "voice_caption" | "style_caption"
            | "speaker" => Value::String(text),
            _ => serde_json::from_str(&text).unwrap_or(Value::String(text)),
        };
        if key == "reference_audio" && !out[&key].is_null() {
            let prev = out[&key].take();
            let mut all = match prev {
                Value::Array(v) => v,
                _ => vec![prev],
            };
            all.push(value);
            out[&key] = Value::Array(all);
        } else {
            out[&key] = value;
        }
    }
    Ok(())
}

fn params(req: &mut Http) -> Result<Value> {
    let mut out = json!({});
    if let Some((_, query)) = req.url().split_once('?') {
        form(query, &mut out)?;
    }
    if req.method() == &tiny_http::Method::Post {
        let mut data = Vec::new();
        req.as_reader().take(1_048_577).read_to_end(&mut data)?;
        ensure!(data.len() <= 1_048_576, "Request too large");
        if data.is_empty() {
            return Ok(out);
        }
        if req.headers().iter().any(|h| {
            h.field.equiv("Content-Type")
                && h.value
                    .as_str()
                    .starts_with("application/x-www-form-urlencoded")
        }) {
            form(std::str::from_utf8(&data)?, &mut out)?;
        } else {
            let v: Value = serde_json::from_slice(&data)?;
            out.as_object_mut()
                .unwrap()
                .extend(v.as_object().context("Expected JSON object")?.clone());
        }
    }
    Ok(out)
}

fn flag(v: &Value) -> bool {
    !matches!(
        v.as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| v.to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "" | "0" | "false" | "none" | "null" | "off" | "close" | "c" | "no"
    )
}

fn path(p: &Path) -> Result<PathBuf> {
    let name = p.to_string_lossy().replace('\\', "/");
    ensure!(
        !name.starts_with("//")
            && p.extension()
                .is_some_and(|x| ["wav", "mp3", "flac", "ogg", "m4a", "aac"]
                    .iter()
                    .any(|ext| x.eq_ignore_ascii_case(ext)))
            && p.is_file(),
        "Expected an existing local WAV, MP3, FLAC, Ogg Vorbis or AAC file"
    );
    Ok(p.canonicalize()?)
}

fn refs(body: &Value, local: bool) -> Result<Option<Reference>> {
    for key in [
        "reference_audio",
        "refer_wav_path",
        "ref_audio_path",
        "ref_wavs",
        "ref_wav",
    ] {
        let v = &body[key];
        if v.is_null() || v == "" || v.as_array().is_some_and(Vec::is_empty) {
            continue;
        }
        ensure!(local, "Local file paths require a loopback connection");
        let list = match serde_json::from_value(v.clone())? {
            Reference::File(p) => vec![p],
            Reference::Files(paths) => paths,
        };
        ensure!(list.len() <= 32, "Too many reference files");
        return Ok(Some(Reference::Files(
            list.iter().map(|p| path(p)).collect::<Result<Vec<_>>>()?,
        )));
    }
    Ok(None)
}

fn voices(dir: &str) -> BTreeMap<String, Value> {
    let mut map = BTreeMap::from([("default".to_owned(), json!({}))]);
    if let Ok(entries) = std::fs::read_dir(dir) {
        for dir in entries.flatten().map(|e| e.path()) {
            let Ok(s) = std::fs::read_to_string(dir.join("voice.json")) else {
                continue;
            };
            let Ok(mut profile) = serde_json::from_str::<Value>(s.trim_start_matches('\u{feff}'))
            else {
                continue;
            };
            if !profile.is_object() {
                continue;
            }
            let Some(name) = profile["name"]
                .as_str()
                .or_else(|| dir.file_name()?.to_str())
                .map(str::to_owned)
            else {
                continue;
            };
            let v = &mut profile["reference_audio"];
            if v.is_null() && dir.join("reference.wav").is_file() {
                *v = json!("reference.wav")
            }
            if v.is_string() {
                *v = json!([v.take()]);
            }
            if let Some(paths) = v.as_array_mut() {
                for p in paths {
                    if let Some(s) = p.as_str() {
                        *p = json!(dir.join(s));
                    }
                }
            }
            if !name.is_empty() && refs(&profile, true).is_ok() {
                map.insert(name, profile);
            }
        }
    }
    map
}

fn speed(body: &Value) -> Result<f64> {
    let v = body.get("speed").or_else(|| body.get("speed_factor"));
    let Some(v) = v else { return Ok(1.) };
    let value = v
        .as_f64()
        .or_else(|| v.as_str()?.parse().ok())
        .context("Expected numeric speed")?;
    ensure!(
        (0.25..=4.).contains(&value),
        "Expected speed between 0.25 and 4"
    );
    Ok(value)
}
fn options(state: &State, mut body: Value, route: &str, local: bool) -> Result<Request> {
    if route == SPEECH {
        for key in ["model", "language_type", "voice"] {
            ensure!(
                body.get(key).is_none_or(Value::is_string),
                "Invalid voice or language"
            );
        }
        let model = body["model"].as_str().unwrap_or(MODEL).to_ascii_lowercase();
        ensure!(matches!(model.as_str(), MODEL | LEGACY), "Invalid model");
    }
    if flag(&body["lora_adapter"]) {
        bail!("lora_adapter is not accepted on synthesis requests; POST /lora/switch and pass lora_id");
    }
    let lora_id = body["lora_id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    crate::emotion::apply(&mut body)?;
    let mut references = refs(&body, local)?;
    if let Some(id) = &lora_id {
        ensure!(
            id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
            "invalid lora_id"
        );
        let root = state
            .lora_root
            .as_ref()
            .context("lora_root not configured; start server with --lora-root")?;
        let active = state.active_lora.lock().unwrap().clone();
        ensure!(
            active.as_deref() == Some(id.as_str()),
            "lora_id {id} is not active; POST /lora/switch first"
        );
        let char_dir = root.join(id);
        let voices_path = char_dir.join("voices.json");
        let lora_voices: serde_json::Map<String, Value> = fs::read(&voices_path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .and_then(|v| v.as_object().cloned())
            .with_context(|| {
                format!(
                    "lora voices.json missing or invalid: {}",
                    voices_path.display()
                )
            })?;
        let voice_key = if let Some(v) = body["voice"].as_str().filter(|s| !s.is_empty()) {
            ensure!(lora_voices.contains_key(v), "invalid lora voice: {v}");
            v.to_owned()
        } else if lora_voices.contains_key(&format!("{id}_neutral")) {
            format!("{id}_neutral")
        } else if lora_voices.contains_key(id) {
            id.clone()
        } else {
            lora_voices
                .keys()
                .next()
                .cloned()
                .context("lora voices.json has no variants")?
        };
        let profile = &lora_voices[&voice_key];
        let no_ref = profile["no_ref"].as_bool().unwrap_or(false);
        if references.is_none() && !flag(&body["voice_caption"]) && !no_ref {
            if let Some(arr) = profile["ref_wavs"].as_array() {
                let mut list = Vec::new();
                for v in arr {
                    if let Some(rel) = v.as_str() {
                        let p = char_dir.join(rel);
                        if p.is_file() {
                            list.push(path(&p)?);
                        }
                    }
                }
                if !list.is_empty() {
                    references = Some(Reference::Files(list));
                }
            }
        }
    }
    if lora_id.is_none() {
        let name = body["voice"]
            .as_str()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                if references.is_none() {
                    body["speaker"].as_str()
                } else {
                    None
                }
            });
        let use_default =
            route != NATIVE && references.is_none() && !flag(&body["voice_caption"]);
        if name.is_some() || use_default {
            let name = name.unwrap_or(&state.default_voice);
            let profiles = voices(&state.voice_dir);
            let profile = profiles.get(name).context("Invalid voice")?;
            if references.is_none() && !flag(&body["voice_caption"]) {
                if name == state.default_voice {
                    references = state.default_ref.lock().unwrap().clone();
                }
                if references.is_none() {
                    references = refs(profile, true)?;
                }
                if references.is_none() && body["voice_caption"].is_null() {
                    body["voice_caption"] = profile["voice_caption"].clone();
                }
            }
            if body["style_caption"].is_null() && body["emotion_text"].is_null() {
                body["style_caption"] = profile["style_caption"].clone();
            }
        }
    }
    let map = body.as_object_mut().context("Expected JSON object")?;
    for key in [
        "reference_audio",
        "refer_wav_path",
        "ref_audio_path",
        "ref_wavs",
        "ref_wav",
        "lora_id",
        "lora_adapter",
    ] {
        map.remove(key);
    }
    if route == SPEECH {
        if let Some(s) = map.remove("input") {
            map.insert("text".into(), s);
        }
    }
    for key in ["seed", "num_steps", "steps"] {
        if map.get(key).is_some_and(Value::is_null) {
            map.remove(key);
        }
    }
    if let Some(defaults) = state.defaults.as_object() {
        for (k, v) in defaults {
            if !v.is_null()
                && !map.contains_key(k)
                && !(k == "num_steps" && map.contains_key("steps"))
            {
                map.insert(k.clone(), v.clone());
            }
        }
    }
    let mut request: Request = serde_json::from_value(body)?;
    request.reference_audio = references;
    if let Some(p) = &request.continuation_wav {
        ensure!(local, "Local file paths require a loopback connection");
        request.continuation_wav = Some(path(p)?);
    }
    ensure!(
        !request.text.trim().is_empty() && request.text.chars().count() <= 4096,
        "Expected 1-4096 characters"
    );
    ensure!(
        request.reference_audio.is_none()
            || request
                .voice_caption
                .as_deref()
                .unwrap_or("")
                .trim()
                .is_empty(),
        "Cannot combine reference audio and voice caption"
    );
    Ok(request)
}

fn header(k: &str, v: impl ToString) -> Header {
    Header::from_bytes(k, v.to_string()).expect("ASCII-only header")
}
type Reply = Response<std::io::Cursor<Vec<u8>>>;
fn data(bytes: Vec<u8>, mime: &str) -> Reply {
    Response::from_data(bytes).with_header(header("Content-Type", mime))
}
fn message(v: Value) -> Reply {
    data(v.to_string().into_bytes(), "application/json")
}

struct Stream {
    request: Request,
    speed: f64,
    phrases: Vec<String>,
    legacy: bool,
    framed: bool,
    wav: bool,
}

impl Stream {
    fn rate(&self) -> usize {
        if self.legacy {
            24000
        } else {
            48000
        }
    }
    fn mime(&self) -> &'static str {
        if self.legacy {
            "application/x-ndjson"
        } else if self.framed {
            "application/octet-stream"
        } else if self.wav {
            "audio/wav"
        } else {
            "audio/pcm"
        }
    }
    fn packet(&self, state: &State, i: usize) -> Result<Vec<u8>> {
        let samples = audio::tempo(
            state.render(&self.request, &self.phrases[i])?.samples,
            self.speed,
        )?;
        if self.legacy {
            return stream::ndjson(&samples);
        }
        let mut bytes = audio::wav(&samples)?;
        if !self.wav || (!self.framed && i != 0) {
            bytes.drain(..44);
        } else if !self.framed && self.phrases.len() > 1 {
            bytes[4..8].fill(255);
            bytes[40..44].fill(255);
        }
        if self.framed {
            bytes.splice(..0, (bytes.len() as u32).to_be_bytes());
        }
        Ok(bytes)
    }
    fn write(self, http: Http, state: &State, first: Vec<u8>) -> Result<()> {
        let mut w = http.into_writer();
        write!(w,"HTTP/1.1 200 OK\r\nContent-Type: {}\r\nX-Sample-Rate: {}\r\nX-TTS-Segments: {}\r\nX-Accel-Buffering: no\r\nCache-Control: no-store\r\nTransfer-Encoding: chunked\r\n\r\n",
               self.mime(),self.rate(),self.phrases.len())?;
        let mut packet = |bytes: &[u8]| -> std::io::Result<()> {
            write!(w, "{:X}\r\n", bytes.len())?;
            w.write_all(bytes)?;
            w.write_all(b"\r\n")?;
            w.flush()
        };
        packet(&first)?;
        for i in 1..self.phrases.len() {
            packet(&self.packet(state, i)?)?;
        }
        w.write_all(b"0\r\n\r\n")?;
        w.flush()?;
        Ok(())
    }
}

enum Output {
    Single(Reply),
    Multiple(Box<Stream>, Vec<u8>),
}
fn legacy_wav(pcm: &[u8]) -> Vec<u8> {
    let len = pcm.len() as u32;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(len + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&24000u32.to_le_bytes());
    wav.extend_from_slice(&48000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&len.to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}
fn synthesize(state: &State, mut body: Value, route: &str, local: bool) -> Result<Output> {
    if body.get("speed").is_none()
        && body.get("speed_factor").is_none()
        && !state.audio["speed"].is_null()
    {
        body["speed"] = state.audio["speed"].clone();
    }
    let speed = speed(&body)?;
    let legacy = route == SPEECH && body.get("input").is_none();
    let streaming = ["stream", "stream_mode", "streaming_mode"]
        .iter()
        .any(|k| flag(&body[*k]));
    let fmt = body["response_format"]
        .as_str()
        .filter(|s| !s.is_empty())
        .or(body["media_type"].as_str())
        .or_else(|| state.audio["format"].as_str().filter(|_| !legacy))
        .unwrap_or("wav")
        .to_ascii_lowercase();
    ensure!(
        fmt == "wav"
            || (!legacy
                && (fmt == "pcm"
                    || (!streaming && matches!(fmt.as_str(), "flac" | "ogg" | "mp3")))),
        "Invalid format for this request"
    );
    let framed = body["stream_format"] == "framed";
    let cut = body["cut_punc"].as_str().unwrap_or_default().to_owned();
    let request = options(state, body, route, local)?;
    let mut chunks = vec![];
    if route == "/" {
        for part in request.text.split_inclusive(|c: char| {
            c == '\n' || ("，。？！,.?!~：:—…".contains(c) && cut.contains(c))
        }) {
            if part.chars().any(char::is_alphanumeric) {
                chunks.push(part.trim().to_owned());
            }
        }
        ensure!(chunks.len() <= 64, "At most 64 segments");
    }
    if chunks.is_empty() {
        chunks.push(request.text.clone());
    }
    if streaming {
        let phrases: Vec<_> = chunks.iter().flat_map(|s| stream::segment(s)).collect();
        ensure!(
            (1..=128).contains(&phrases.len()),
            "Expected 1-128 spoken phrases"
        );
        ensure!(
            phrases.len() == 1 || (request.seconds.is_none() && request.continuation_wav.is_none()),
            "Whole-text seconds or continuation require nonstreaming"
        );
        let s = Stream {
            request,
            speed,
            phrases,
            legacy,
            framed,
            wav: fmt == "wav",
        };
        let first = s.packet(state, 0)?;
        return Ok(Output::Multiple(Box::new(s), first));
    }
    let mut stats = Value::Null;
    let mut samples = Vec::new();
    let mut total = 0.;
    let mut queue = 0.;
    for text in &chunks {
        let clip = state.render(&request, text)?;
        samples.extend(clip.samples);
        ensure!(
            samples.len() <= 48000 * 600,
            "Combined audio exceeds ten minutes"
        );
        stats = clip.stats;
        total += stats["total_ms"].as_f64().unwrap_or_default();
        queue += stats["queue_s"].as_f64().unwrap_or_default();
    }
    let encoding = Instant::now();
    let samples = audio::tempo(samples, speed)?;
    let rate = if legacy { 24000 } else { 48000 };
    stats["speed"] = json!(speed);
    stats["sample_rate"] = json!(rate);
    stats["audio_s"] = json!(samples.len() as f64 / 48000.);
    stats["segments"] = json!(chunks.len());
    stats["total_s"] = json!(total * 0.001);
    stats["queue_s"] = json!(queue);
    let response = if legacy {
        let pcm = stream::pcm24(&samples)?;
        let wav = legacy_wav(&pcm);
        message(json!({"output":{"audio":{"id":state.store(wav)}}}))
    } else {
        if !matches!(fmt.as_str(), "wav" | "pcm") {
            let (bytes, mime) = crate::compressed::encode(&samples, &fmt)?;
            data(bytes, mime)
        } else {
            let mut bytes = audio::wav(&samples)?;
            if fmt == "pcm" {
                bytes.drain(..44);
                data(bytes, "audio/pcm")
            } else {
                data(bytes, "audio/wav")
            }
        }
    };
    stats["encoding_s"] = json!(encoding.elapsed().as_secs_f64());
    Ok(Output::Single(
        response
            .with_header(header("X-Sample-Rate", rate))
            .with_header(header("X-TTS-Stats", stats)),
    ))
}

fn route(state: &State, route: &str, body: Value, local: bool) -> Result<Output> {
    let response = match route {
        "/monitor" => message(monitor_snapshot(state, &body)),
        "/healthz" | "/health" | "/stats" => message(state.health()),
        "/devices" => message(state.devices.clone()),
        "/v1/voices" => message(json!({"data":voices(&state.voice_dir).keys().map(|name|
            json!({"voice":name,"speaker_name":name,"supported_models":[MODEL,LEGACY]})).collect::<Vec<_>>()})),
        "/lora/list" => message(state.list_loras()),
        "/lora/switch" => message(state.switch_lora(&body)?),
        "/lora/unload" => message(state.unload_lora()?),
        "/control" => {
            ensure!(local, "Local control only");
            match body["command"].as_str() {
                Some("restart") => state.restart.store(true, SeqCst),
                Some("exit") => (),
                _ => bail!("Expected restart or exit"),
            }
            state.stop.store(true, SeqCst);
            message(Value::Null)
        }
        "/change_refer" => {
            ensure!(local, "Local control only");
            let refs = refs(&body, local)?;
            ensure!(
                refs.is_some() || body["reset"] == true,
                "Expected refer_wav_path or reset=true"
            );
            *state.default_ref.lock().unwrap() = refs;
            message(json!({"code":0,"message":"Success"}))
        }
        "/" | SPEECH | NATIVE => return synthesize(state, body, route, local),
        p if p.starts_with("/v1/audio/") => {
            let bytes = state.download(&p[10..]).context("Audio unavailable")?;
            data(bytes, "audio/wav")
        }
        _ => bail!("Not found"),
    };
    Ok(Output::Single(response))
}

fn handle(mut http: Http, state: &State) -> Result<()> {
    let local = http
        .remote_addr()
        .is_some_and(|addr| addr.ip().is_loopback());
    let route_name = http.url().split('?').next().unwrap_or_default().to_owned();
    if http.headers().iter().any(|h| {
        h.field.equiv("Sec-Fetch-Site") && h.value.as_str().eq_ignore_ascii_case("cross-site")
    }) {
        http.respond(message(json!({"detail":"Cross-site request denied"})).with_status_code(403))?;
        return Ok(());
    }
    use tiny_http::Method::{Get, Post};
    let allowed = match route_name.as_str() {
        SPEECH | NATIVE => http.method() == &Post,
        "/" | "/change_refer" | "/control" => matches!(http.method(), Get | Post),
        "/healthz" | "/monitor" | "/v1/voices" => http.method() == &Get,
        p if p.starts_with("/v1/audio/") => http.method() == &Get,
        _ => true,
    };
    if !allowed {
        http.respond(message(json!({"detail":"Method Not Allowed"})).with_status_code(405))?;
        return Ok(());
    }
    if route_name == "/api-ws/v1/realtime" {
        return stream::websocket(http, |text, session| {
            let mut body = session.clone();
            body["text"] = json!(text);
            let request = options(state, body, SPEECH, local)?;
            let speed = speed(session)?;
            audio::tempo(state.render(&request, text)?.samples, speed)
        });
    }
    let response = match params(&mut http).and_then(|body| route(state, &route_name, body, local)) {
        Ok(Output::Single(resp)) => resp,
        Ok(Output::Multiple(stream, first)) => return stream.write(http, state, first),
        Err(e) => {
            let msg = e.to_string();
            let code: u16 = match msg.as_str() {
                "Inference queue full" => 429,
                "Inference queue timeout" => 504,
                "Local control only" | "Local file paths require a loopback connection" => 403,
                "Audio unavailable" | "Not found" => 404,
                "LoRA unavailable" => 501,
                "Service shutting down" | "Inference worker stopped" => 503,
                _ if e.chain().any(|cause| {
                    let s = cause.to_string().to_ascii_lowercase().replace('_', " ");
                    s.contains("memory budget")
                        || s.contains("out of memory")
                        || s.contains("out of device memory")
                        || s.contains("out of host memory")
                }) =>
                {
                    503
                }
                _ => 400,
            };
            let detail = if route_name.starts_with("/v1/") {
                json!({"detail":msg})
            } else {
                json!({"code":code,"message":msg})
            };
            message(detail).with_status_code(code)
        }
    };
    http.respond(response)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_pcm_round_trip() -> Result<()> {
        let pcm = [1u8, 0, 128, 0, 0, 128];
        let bytes = legacy_wav(&pcm);
        let reader = hound::WavReader::new(std::io::Cursor::new(bytes))?;
        assert_eq!(reader.spec().sample_rate, 24000);
        assert_eq!(
            reader
                .into_samples::<i16>()
                .collect::<Result<Vec<_>, _>>()?,
            [1, 128, -32768]
        );
        assert_eq!(speed(&json!({"speed_factor":"1.15"}))?, 1.15);
        assert!(speed(&json!({"speed":0})).is_err());
        Ok(())
    }
    #[test]
    fn url_form() -> Result<()> {
        let mut params = json!({});
        form("text=%E3%81%82+1&seed=42&seconds=2.5&trim_tail=false&reference_audio=a&reference_audio=b",&mut params)?;
        assert_eq!(
            params,
            json!({"text":"あ 1","seed":42,"seconds":2.5,"trim_tail":false,"reference_audio":["a","b"]})
        );
        assert!(decode("%zz").is_err());
        assert!(!flag(&Value::Null));
        assert!(!flag(&json!("close")));
        assert!(flag(&json!("normal")));
        Ok(())
    }
    #[test]
    fn reject_remote_paths() {
        for k in [
            "ref_wav",
            "ref_wavs",
            "reference_audio",
            "refer_wav_path",
            "ref_audio_path",
        ] {
            assert!(refs(&json!({k:"audio.wav"}), false).is_err());
        }
    }
}

#[test]
fn bounded_monitor_history() {
    let mut s = Snapshot {
        info: Value::Null,
        finished: 0,
        failed: 0,
        history: VecDeque::new(),
    };
    for i in 0..257 {
        s.finish(json!({"last":{"samples":48000}}), i != 256, i);
    }
    assert_eq!((s.history.len(), s.history[0].id, s.failed), (256, 2, 1));
    assert_eq!(s.history[254].samples, 48000);
    assert_eq!(s.history[255].samples, 0);
}

fn monitor_snapshot(state: &State, body: &Value) -> Value {
    let since = if body["session"].as_u64() == Some(state.session) {
        body["since"].as_u64().unwrap_or_default()
    } else {
        0
    };
    let s = state.info.lock().unwrap();
    let mut data = s.info.clone();
    let rows: Vec<_> = s.history.iter().filter(|r| r.id > since).copied().collect();
    let (finished, failed) = (s.finished, s.failed);
    drop(s);
    data["session"] = json!(state.session);
    data["uptime_ms"] = json!(state.started.elapsed().as_millis());
    data["jobs_finished"] = json!(finished);
    data["failed"] = json!(failed);
    data["history"] = json!(rows);
    data["pending"] = json!(state.pending.load(SeqCst));
    data["inference_busy"] = json!(state.running.load(SeqCst));
    data
}

// One JSON cursor per line, one snapshot per reply. No HTTP routing or control commands.
fn monitor_pipe(state: &State, address: &str) -> Result<()> {
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lines() {
        let cursor: Value = serde_json::from_str(&line?)?;
        let mut snapshot = monitor_snapshot(state, &cursor);
        snapshot["listen"] = json!(address);
        serde_json::to_writer(&mut out, &snapshot)?;
        writeln!(out)?;
        out.flush()?;
    }
    Ok(())
}
