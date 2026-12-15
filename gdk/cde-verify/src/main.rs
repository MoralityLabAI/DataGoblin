//! cde-verify: the CDE Certificate Verify GDK app.
//!
//!   cde-verify run (--prompt TEXT | --skill NAME [--args TEXT]) [options]
//!   cde-verify skills [--root DIR] [--skills-dir DIR]...
//!   cde-verify tools [options]
//!   cde-verify lean [plan|run NAME] [--root DIR]
//!
//! `run` prints one JSON receipt and appends it to `--receipts`
//! (default `<state dir>/receipts.jsonl`).

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use cde_verify_gdk::agent::{Agent, AgentSetup, ApprovePolicy, ToolMode};
use cde_verify_gdk::skills::SkillSet;
use cde_verify_gdk::tools::CdeTools;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

const USAGE: &str = "usage: cde-verify (run (--prompt TEXT | --skill NAME [--args TEXT]) | skills | tools | lean [plan|run NAME]) [--root DIR] \
[--base-url URL] [--model ID] [--tool-mode native|text] [--approve read-only] \
[--max-turns N] [--max-tokens N] [--context N] [--temperature F] [--timeout-secs N] \
[--state-dir DIR] [--receipts FILE] [--skills-dir DIR]...";

struct Args {
    command: String,
    root: PathBuf,
    base_url: String,
    model: String,
    tool_mode: ToolMode,
    approve: ApprovePolicy,
    max_turns: u32,
    max_tokens: i32,
    context: usize,
    temperature: f32,
    timeout_secs: u64,
    state_dir: Option<PathBuf>,
    receipts: Option<PathBuf>,
    skills_dirs: Vec<PathBuf>,
    prompt: Option<String>,
    skill: Option<String>,
    op: Option<String>,
    skill_args: String,
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| default.to_string())
}

fn loopback(url: &str) -> bool {
    ["http://127.0.0.1:", "http://localhost:", "http://[::1]:"].iter().any(|prefix| url.starts_with(prefix))
}

fn parse_args() -> Result<Args> {
    let mut raw = std::env::args().skip(1).peekable();
    let command = match raw.peek().map(String::as_str) {
        Some("run" | "skills" | "tools" | "lean") => raw.next().unwrap(),
        Some("--help" | "-h") | None => bail!("{USAGE}"),
        Some(_) => "run".to_string(),
    };
    let mut args = Args {
        command,
        root: PathBuf::from(env_or("CDE_VERIFY_ROOT", ".")),
        base_url: env_or("CDE_VERIFY_BASE_URL", "http://127.0.0.1:18090/v1"),
        model: env_or("CDE_VERIFY_MODEL", "inkling-2-mini"),
        tool_mode: ToolMode::Native,
        approve: ApprovePolicy::ReadOnly,
        max_turns: 12,
        max_tokens: 2048,
        context: 32768,
        temperature: 0.2,
        timeout_secs: 900,
        state_dir: None,
        receipts: None,
        skills_dirs: Vec::new(),
        prompt: None,
        skill: None,
        op: None,
        skill_args: String::new(),
    };
    while let Some(flag) = raw.next() {
        let mut value = || raw.next().ok_or_else(|| anyhow!("{flag} needs a value"));
        match flag.as_str() {
            "--root" => args.root = PathBuf::from(value()?),
            "--base-url" => args.base_url = value()?,
            "--model" => args.model = value()?,
            "--tool-mode" => {
                args.tool_mode = match value()?.as_str() {
                    "native" => ToolMode::Native,
                    "text" => ToolMode::Text,
                    other => bail!("--tool-mode {other}: native or text"),
                }
            }
            "--approve" => {
                let raw = value()?;
                args.approve =
                    ApprovePolicy::parse(&raw).ok_or_else(|| anyhow!("--approve {raw}: read-only"))?;
            }
            "--max-turns" => args.max_turns = value()?.parse()?,
            "--max-tokens" => args.max_tokens = value()?.parse()?,
            "--context" => args.context = value()?.parse()?,
            "--temperature" => args.temperature = value()?.parse()?,
            "--timeout-secs" => args.timeout_secs = value()?.parse()?,
            "--state-dir" => args.state_dir = Some(PathBuf::from(value()?)),
            "--receipts" => args.receipts = Some(PathBuf::from(value()?)),
            "--skills-dir" => args.skills_dirs.push(PathBuf::from(value()?)),
            "--prompt" => args.prompt = Some(value()?),
            "--skill" => args.skill = Some(value()?),
            "--op" => args.op = Some(value()?),
            "--args" => args.skill_args = value()?,
            "--help" | "-h" => bail!("{USAGE}"),
            other => {
                if args.command == "lean" && !other.starts_with("--") {
                    if other == "run" {
                        continue;
                    }
                    args.op = Some(other.to_string());
                    continue;
                }
                bail!("unknown flag {other}");
            }
        }
    }
    args.root = std::fs::canonicalize(&args.root)
        .map_err(|e| anyhow!("--root {}: {e}", args.root.display()))?;
    if args.skills_dirs.is_empty() {
        args.skills_dirs.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("skills"));
    }
    if !loopback(&args.base_url) {
        bail!("{0}: CDE Certificate Verify talks to local model servers only (http://127.0.0.1:PORT/v1)", args.base_url);
    }
    if !args.base_url.ends_with('/') {
        args.base_url.push('/');
    }
    if args.command == "run" && args.prompt.is_none() && args.skill.is_none() {
        bail!("run needs --prompt or --skill");
    }
    Ok(args)
}

fn state_dir(args: &Args) -> PathBuf {
    args.state_dir.clone().unwrap_or_else(|| args.root.join("runs").join("cde-verify"))
}

fn setup(args: &Args) -> AgentSetup {
    AgentSetup {
        base_url: args.base_url.clone(),
        served_model: args.model.clone(),
        tool_mode: args.tool_mode,
        context_tokens: args.context,
        max_tokens: args.max_tokens,
        max_turns: args.max_turns,
        temperature: args.temperature,
        policy: args.approve,
        timeout: Duration::from_secs(args.timeout_secs),
    }
}

fn append_receipt(args: &Args, receipt: &Value) -> Result<()> {
    let path = args.receipts.clone().unwrap_or_else(|| state_dir(args).join("receipts.jsonl"));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
    writeln!(file, "{receipt}")?;
    Ok(())
}

async fn run_once(args: &Args, tools: Arc<CdeTools>, skills: Arc<SkillSet>, prompt: &str) -> Result<Value> {
    let started = Instant::now();
    let agent = Agent::new(setup(args), tools, skills)?;
    agent.push_user(prompt);
    let error = agent.run(CancellationToken::new()).await.err().map(|e| format!("agent_error: {e:#}"));
    let receipt = agent.receipt(prompt, started, error);
    append_receipt(args, &receipt)?;
    Ok(receipt)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = parse_args()?;
    let skills = Arc::new(SkillSet::discover(&args.skills_dirs));
    if args.command == "skills" {
        for skill in &skills.entries {
            println!(
                "{}",
                json!({"name": skill.name, "description": skill.description, "path": skill.path,
                       "supportingFiles": skill.supporting_files.len()})
            );
        }
        return Ok(());
    }
    if args.command == "lean" {
        let sub = args.op.as_deref().unwrap_or("plan");
        if sub == "plan" {
            println!("{}", cde_verify_gdk::lean::plan(&args.root));
        } else {
            println!("{}", cde_verify_gdk::lean::run_op(&args.root, sub, 0));
        }
        std::process::exit(0);
    }
    let tools = CdeTools::new(args.root.clone())?;
    let code = match args.command.as_str() {
        "tools" => {
            let mut names: Vec<String> = tools.names().into_iter().collect();
            names.sort();
            println!(
                "{}",
                json!({"tools": names, "readOnly": tools.read_only, "skills": skills.names(),
                       "approve": args.approve.as_str(), "maxTier": args.approve.max_tier(),
                       "instructions": tools.instructions})
            );
            0
        }
        _ => {
            let prompt = match (&args.prompt, &args.skill) {
                (Some(prompt), _) => prompt.clone(),
                (None, Some(skill)) => format!("/{skill} {}", args.skill_args).trim_end().to_string(),
                (None, None) => unreachable!(),
            };
            let receipt = run_once(&args, tools, skills, &prompt).await?;
            println!("{receipt}");
            if receipt["error"].is_string() { 1 } else { 0 }
        }
    };
    std::process::exit(code);
}
