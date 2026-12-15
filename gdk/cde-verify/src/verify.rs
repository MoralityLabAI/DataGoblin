//! Offline CDE-final certificate verification. Never claims a pass a check did not return.
use anyhow::{Context, Result};
use serde_json::{json, Value};
use sha2::Digest;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
#[derive(Debug, Default)]
pub struct CheckOutcome { pub name: String, pub passed: bool, pub detail: String }
#[derive(Debug, Default)]
pub struct VerifyReport { pub root: String, pub verdict: String, pub checks: Vec<CheckOutcome>, pub all_passed: bool }
fn sha256_hex(d: &[u8]) -> String { let mut h = sha2::Sha256::new(); h.update(d); format!("{:x}", h.finalize()) }
fn is_hex64(s: &str) -> bool { s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit()) }
fn manifest(path: &Path) -> Result<HashMap<String, String>> {
    let mut m = HashMap::new();
    for line in fs::read_to_string(path)?.lines() {
        if line.trim().is_empty() { continue; }
        let Some((checksum, name)) = line.split_once("  ") else { anyhow::bail!("bad line") };
        let name = name.trim().to_string();
        if !is_hex64(checksum) || m.contains_key(&name) { anyhow::bail!("bad line") }
        if !name.starts_with("research/") || name.contains("..") || Path::new(&name).is_absolute() { anyhow::bail!("unsafe path") }
        m.insert(name, checksum.to_string());
    }
    Ok(m)
}
fn git(root: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let out = Command::new("git").args(args).current_dir(root).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).output().context("git failed")?;
    if !out.status.success() { anyhow::bail!("git {:?} failed", args) }
    Ok(out.stdout)
}
fn formulas(text: &str) -> Vec<String> {
    let mut out = Vec::new(); let mut i = 0;
    while let Some(pos) = text[i..].find("b!\"") {
        let s = i + pos + 3;
        if let Some(e) = text[s..].find('"') { out.push(text[s..s + e].to_string()); i = s + e + 1; } else { break; }
    }
    out
}
pub fn run_verify(root: &Path, generated: bool) -> VerifyReport {
    let mut r = VerifyReport { root: root.display().to_string(), verdict: "UNKNOWN".into(), checks: Vec::new(), all_passed: false };
    let research = root.join("research").join("cde-final");
    let receipts = research.join("receipts");
    let q: Value = match serde_json::from_str(&fs::read_to_string(research.join("QUALIFICATION.json")).unwrap_or_default()) {
        Ok(v) => v,
        Err(e) => { r.checks.push(CheckOutcome { name: "qualification_json".into(), passed: false, detail: e.to_string() }); return r; }
    };
    r.verdict = q["verdict"].as_str().unwrap_or("UNKNOWN").to_string();
    let principal = q["principal"].as_array().cloned().unwrap_or_default();
    let exp = manifest(&research.join("SHA256SUMS")).unwrap_or_default();
    let mut blob_ok = true; let mut blob_d = format!("{} blobs", exp.len());
    for (name, checksum) in &exp {
        match Command::new("git").args(["cat-file", "blob", &format!("HEAD:{name}")]).current_dir(root).output() {
            Ok(o) if o.status.success() => { if sha256_hex(&o.stdout) != *checksum { blob_ok = false; blob_d = format!("mismatch: {name}"); break; } }
            _ => { blob_ok = false; blob_d = format!("missing: {name}"); break; }
        }
    }
    r.checks.push(CheckOutcome { name: "sha256_blobs".into(), passed: blob_ok, detail: blob_d });
    let upstream = git(root, &["diff", "--name-only", "10d28d81e67c5d8907b804326211042880934c62", "HEAD", "--", ".", ":!research"])
        .map(|v| String::from_utf8_lossy(&v).trim().to_string()).unwrap_or_else(|_| "git diff failed".into());
    r.checks.push(CheckOutcome { name: "upstream_unchanged".into(), passed: upstream.is_empty(), detail: if upstream.is_empty() { "no diff".into() } else { upstream.chars().take(200).collect() } });
    let mut r_ok = true; let mut r_d = Vec::new();
    for name in ["build", "replay", "smoke", "export", "history", "Controls", "audit"] {
        let text = fs::read_to_string(receipts.join(format!("{name}.txt"))).unwrap_or_default();
        let exit = text.lines().last().and_then(|l| serde_json::from_str::<Value>(l).ok()).and_then(|v| v["exit"].as_i64());
        if exit == Some(0) { r_d.push(format!("{name}:0")); } else { r_ok = false; r_d.push(format!("{name}:{exit:?}")); }
    }
    r.checks.push(CheckOutcome { name: "receipt_exit_codes".into(), passed: r_ok, detail: r_d.join(" ") });
    let printed = formulas(&fs::read_to_string(research.join("Targets.lean")).unwrap_or_default());
    let expected: Vec<String> = principal.iter().filter_map(|a| a["formula"].as_str().map(String::from)).collect();
    r.checks.push(CheckOutcome { name: "principal_formulas".into(), passed: printed == expected, detail: if printed == expected { format!("{} formulas", printed.len()) } else { format!("expected {expected:?}, got {printed:?}") } });
    let smoke = root.join("research").join("cde-16").join("smoke");
    let sizes: Vec<Value> = serde_json::from_str(&fs::read_to_string(receipts.join("sizes.json")).unwrap_or_default()).unwrap_or_default();
    let mut smoke_ok = true; let mut s_d = Vec::new();
    for label in ["signed-objective", "homogeneous-signed", "empty-zero"] {
        let sel = sizes.iter().find(|s| s["label"].as_str() == Some(label));
        let word = fs::read(smoke.join(format!("{label}.word")));
        let formula = fs::read_to_string(smoke.join(format!("{label}.formula")));
        match (word, formula, sel) {
            (Ok(w), Ok(f), Some(s)) => {
                if sha256_hex(&w) == s["sha256"].as_str().unwrap_or("") && f.trim() == s["formula"].as_str().unwrap_or("") { s_d.push(format!("{label}:ok")); }
                else { smoke_ok = false; s_d.push(format!("{label}:MISMATCH")); }
            }
            _ => { smoke_ok = false; s_d.push(format!("{label}:missing")); }
        }
    }
    r.checks.push(CheckOutcome { name: "smoke_hashes".into(), passed: smoke_ok, detail: s_d.join(" ") });
    if generated {
        let gm = manifest(&research.join("GENERATED.sha256")).unwrap_or_default();
        let mut gen_ok = gm.len() == 70;
        let mut gen_d = format!("{} artifacts", gm.len());
        if gen_ok {
            for (name, checksum) in &gm {
                match fs::read(root.join(name)) {
                    Ok(bytes) => { if sha256_hex(&bytes) != *checksum { gen_ok = false; gen_d = format!("mismatch: {name}"); break; } }
                    Err(e) => { gen_ok = false; gen_d = format!("unreadable: {name} ({e})"); break; }
                }
            }
        } else { gen_d = format!("expected 70 artifacts, got {}", gm.len()); }
        r.checks.push(CheckOutcome { name: "generated_artifacts".into(), passed: gen_ok, detail: gen_d });
    }
    r.all_passed = r.checks.iter().all(|c| c.passed);
    r
}
pub fn report_json(r: &VerifyReport) -> Value {
    json!({"root": r.root, "verdict": r.verdict, "all_passed": r.all_passed,
        "checks": r.checks.iter().map(|c| json!({"name": c.name, "passed": c.passed, "detail": c.detail})).collect::<Vec<_>>()})
}
pub fn report_text(r: &VerifyReport) -> String {
    let mut out = format!("CDE Certificate Verification -- {} (verdict: {})\n", r.root, r.verdict);
    for c in &r.checks { out.push_str(&format!("  [{}] {} -- {}\n", if c.passed { "PASS" } else { "FAIL" }, c.name, c.detail)); }
    out.push_str(&format!("ALL CHECKS: {}\n", if r.all_passed { "PASS" } else { "FAIL" }));
    out
}
