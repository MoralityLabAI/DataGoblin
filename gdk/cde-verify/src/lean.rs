//! Pinned Lean operations for the CDE-final research checkout.
//!
//! Each op replays the exact command the receipts record. `lake`/`lean` are
//! resolved from the local elan toolchain (or `CDE_VERIFY_ELAN_BIN`); node is
//! checked on PATH and reported honestly as unavailable when missing.
//! Running an op writes build artifacts in the checkout, so it is only wired
//! as the explicit `lean` CLI subcommand — never as an agent-callable tool.

use serde_json::{json, Value};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

pub struct LeanOp {
    pub name: &'static str,
    pub argv: &'static [&'static str],
    pub timeout_secs: u64,
    pub description: &'static str,
}

pub const OPS: &[LeanOp] = &[
    LeanOp { name: "build", argv: &["lake", "build"], timeout_secs: 3600,
        description: "Full build: 3051 jobs, exit 0, ~453s (recorded)." },
    LeanOp { name: "audit", argv: &["lake", "env", "lean", "-j", "1", "CDEBot/Audit.lean"], timeout_secs: 300,
        description: "Axiom audit over 124 upstream declarations, exit 0, ~23.5s (recorded)." },
    LeanOp { name: "replay", argv: &["lake", "env", "lean", "-j", "1", "-s", "1048576", "research/cde-16/Replay.lean"], timeout_secs: 2400,
        description: "Native decoder replay, 15 PASS lines, exit 0, ~823s (recorded)." },
    LeanOp { name: "smoke", argv: &["lake", "env", "lean", "research/cde-16/Smoke.lean"], timeout_secs: 120,
        description: "Smoke replay, 3 PASS lines, exit 0, ~11.7s (recorded)." },
    LeanOp { name: "controls", argv: &["lake", "env", "lean", "-j", "1", "research/cde-final/Controls.lean"], timeout_secs: 180,
        description: "Controls replay, exit 0, ~9.3s (recorded)." },
    LeanOp { name: "retry", argv: &["lake", "build", "CDEBot.Lob.Scan", "CDEBot.Lob.Schemes"], timeout_secs: 300,
        description: "Incremental retry build, 2686 jobs, exit 0, ~42s (recorded)." },
    LeanOp { name: "stack", argv: &["lake", "-f", "lakefile.stack.toml", "build", "CDEBot.Arith.Template"], timeout_secs: 300,
        description: "Stack-profile build; needs lakefile.stack.toml (absent in this checkout)." },
    LeanOp { name: "measure", argv: &["lean", "-j", "1", "-s", "1048576", "--run", "research/cde-final/Measure.lean", "positive-factor-cancel--shared-templates"], timeout_secs: 400,
        description: "Measure campaign, exit 0, ~35s (recorded)." },
    LeanOp { name: "export", argv: &["node", "research/cde-16/export-words.mjs"], timeout_secs: 900,
        description: "Node export of 5 campaigns + 15 manifests (needs node on PATH)." },
    LeanOp { name: "history", argv: &["node", "research/cde-final/history.mjs"], timeout_secs: 900,
        description: "Node history check, cde-01..15 (needs node on PATH)." },
];

fn elan_bin() -> PathBuf {
    std::env::var("CDE_VERIFY_ELAN_BIN").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from(r"C:\Users\patri\.elan\bin"))
}

fn resolve_tool(argv0: &str, elan: &Path) -> Result<PathBuf, String> {
    match argv0 {
        "lake" => {
            let p = elan.join("lake.exe");
            if p.is_file() { Ok(p) } else { Err(format!("lake not found at {}", p.display())) }
        }
        "lean" => {
            let p = elan.join("lean.exe");
            if p.is_file() { Ok(p) } else { Err(format!("lean not found at {}", p.display())) }
        }
        "node" => {
            let on_path = Command::new("node").arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status()
                .map(|s| s.success()).unwrap_or(false);
            if on_path { Ok(PathBuf::from("node")) } else { Err("node is not on PATH".into()) }
        }
        other => Err(format!("unknown tool {other}")),
    }
}

pub fn plan(root: &Path) -> Value {
    let elan = elan_bin();
    let ops: Vec<Value> = OPS.iter().map(|op| {
        let mut entry = json!({"name": op.name, "description": op.description, "timeout_secs": op.timeout_secs});
        let mut reason: Option<String> = None;
        if let Err(e) = resolve_tool(op.argv[0], &elan) {
            reason = Some(e);
        }
        if op.name == "stack" && !root.join("lakefile.stack.toml").is_file() {
            reason = Some("lakefile.stack.toml is absent in this checkout".into());
        }
        match reason {
            Some(r) => { entry["available"] = json!(false); entry["reason"] = json!(r); }
            None => entry["available"] = json!(true),
        }
        entry
    }).collect();
    json!({"ops": ops, "elanBin": elan.display().to_string(),
           "note": "Running an op writes build artifacts in the research checkout; use the `lean` subcommand, never the agent loop."})
}

pub fn run_op(root: &Path, name: &str, timeout_secs: u64) -> Value {
    let Some(op) = OPS.iter().find(|o| o.name == name) else {
        return json!({"op": name, "exit": null, "passed": false, "error": format!("unknown op {name}")});
    };
    let elan = elan_bin();
    let exe = match resolve_tool(op.argv[0], &elan) {
        Ok(p) => p,
        Err(e) => return json!({"op": name, "exit": null, "passed": false, "error": e}),
    };
    if op.name == "stack" && !root.join("lakefile.stack.toml").is_file() {
        return json!({"op": name, "exit": null, "passed": false,
                     "error": "lakefile.stack.toml is absent in this checkout; the stack op cannot run here"});
    }
    let started = Instant::now();
    let mut cmd = Command::new(&exe);
    cmd.args(&op.argv[1..]).current_dir(root).stdin(Stdio::null())
        .stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return json!({"op": name, "exit": null, "passed": false, "error": format!("spawn failed: {e}")}),
    };
    let effective = if timeout_secs == 0 { op.timeout_secs } else { timeout_secs };
    let deadline = started + std::time::Duration::from_secs(effective);
    let exit: Option<i32>;
    let mut stdout = String::new();
    let mut stderr = String::new();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit = status.code();
                if let Some(mut p) = child.stdout.take() { let _ = read_to_end(&mut p, &mut stdout); }
                if let Some(mut p) = child.stderr.take() { let _ = read_to_end(&mut p, &mut stderr); }
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    stderr.push_str(&format!("timeout after {effective}s"));
                    exit = None;
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            Err(e) => return json!({"op": name, "exit": null, "passed": false, "error": format!("wait failed: {e}")}),
        }
    }
    let seconds = started.elapsed().as_secs_f64();
    let passed = exit == Some(0);
    json!({"op": name, "exit": exit, "passed": passed, "seconds": (seconds * 1000.0).round() / 1000.0,
           "timeout_secs": effective, "stdout_tail": tail(&stdout, 2000),
           "stderr_tail": tail(&stderr, 2000)})
}

fn read_to_end<R: Read>(mut pipe: R, buf: &mut String) -> std::io::Result<()> {
    let mut s = String::new();
    let n = pipe.read_to_string(&mut s)?;
    if n > 0 { buf.push_str(&s); }
    Ok(())
}

fn tail(s: &str, chars: usize) -> String {
    if s.len() <= chars { return s.to_string(); }
    let skip = s.len() - chars;
    let start = s.floor_char_boundary(skip);
    format!("... [{} bytes truncated]\n{}", skip, &s[start..])
}
