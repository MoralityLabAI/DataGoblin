//! Opt-in one-shot local shadow capture. Included only in a disposable runner build.
use std::cell::Cell;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::kernels::{CpuCaps, IsaMode, LinearScratch};
use crate::model::LinearOp;
use crate::quant::PackedData;

#[derive(Clone, Copy)]
struct Visit { physical: usize, visit: usize, pos: usize }
thread_local! { static VISIT: Cell<Option<Visit>> = const { Cell::new(None) }; }
static CLAIMED: AtomicBool = AtomicBool::new(false);

pub struct VisitGuard(Option<Visit>);
impl Drop for VisitGuard {
    fn drop(&mut self) { VISIT.with(|v| v.set(self.0)); }
}
pub fn enter(physical: usize, visit: usize, pos: usize, eligible: bool) -> VisitGuard {
    let next = if eligible { Some(Visit { physical, visit, pos }) } else { None };
    VisitGuard(VISIT.with(|v| v.replace(next)))
}

fn env_usize(name: &str) -> Option<usize> { std::env::var(name).ok()?.parse().ok() }

fn save(path: &Path, header: &[u32; 11], weights: &[crate::quant::Aligned64], scales: &[u16],
        scratch: &LinearScratch, expected: &[f32]) -> io::Result<()> {
    // Fresh directory, private permissions on Unix, no overwrite and no repository path defaults.
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)] { use std::os::unix::fs::DirBuilderExt; builder.mode(0o700); }
    builder.create(path)?;
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; options.mode(0o600); }
    let mut f = io::BufWriter::new(options.open(path.join("projection.bin.partial"))?);
    f.write_all(b"DGNPUC01")?;
    for v in header { f.write_all(&v.to_le_bytes())?; }
    for line in weights { f.write_all(&line.0)?; }
    for v in scales { f.write_all(&v.to_le_bytes())?; }
    let kp = header[7] as usize;
    for v in &scratch.act_q4.qx[..kp] { f.write_all(&[*v as u8])?; }
    for v in &scratch.act_q4.sx[..kp/64] { f.write_all(&v.to_le_bytes())?; }
    for v in &scratch.act_q4.bias_x[..kp/64] { f.write_all(&v.to_le_bytes())?; }
    for v in expected { f.write_all(&v.to_le_bytes())?; }
    f.flush()?;
    f.get_ref().sync_all()?;
    drop(f);
    fs::rename(path.join("projection.bin.partial"), path.join("projection.bin"))
}

pub fn capture(op: u32, linear: &LinearOp, scratch: &LinearScratch, output: &[f32],
               rows: usize, isa: IsaMode, caps: CpuCaps) {
    let Ok(dir) = std::env::var("DG_NPU_CAPTURE_DIR") else { return; };
    if rows != 1 || dir.is_empty() || !Path::new(&dir).is_absolute() || CLAIMED.load(Ordering::Acquire) {
        return;
    }
    let Some(v) = VISIT.with(Cell::get) else { return; };
    let expected_op = if op == 1 { "gate_up" } else { "down" };
    if std::env::var("DG_NPU_CAPTURE_OP").ok().as_deref() != Some(expected_op)
        || env_usize("DG_NPU_CAPTURE_PHYSICAL") != Some(v.physical)
        || env_usize("DG_NPU_CAPTURE_VISIT") != Some(v.visit)
        || env_usize("DG_NPU_CAPTURE_POS") != Some(v.pos) { return; }
    let Some(first) = env_usize("DG_NPU_CAPTURE_FIRST_ROW") else { return; };
    let LinearOp::Dense(w) = linear else { return; };
    let PackedData::Q4P16 { qs, d_f16 } = &w.data else { return; };
    let n = w.out_features;
    let k = w.in_features;
    let kp = w.k_pad;
    if first % 16 != 0 || first >= n || k == 0 || k > 16384 || kp != (k+63)/64*64
        || n > u32::MAX as usize || output.len() != n || scratch.act_q4.qx.len() != kp
        || scratch.act_q4.sx.len() != kp/64 || scratch.act_q4.bias_x.len() != kp/64 { return; }
    let effective = caps.resolve(isa);
    // Match the exact native dispatch rule. Explicit AVX2 is outside this contract.
    let fused = effective == IsaMode::Avx512 && caps.avx512vnni;
    if !fused && isa == IsaMode::Avx2 && effective == IsaMode::Avx2 { return; }
    let count = (n-first).min(32);
    let groups = kp/64;
    let start_tile = first/16;
    let end_tile = start_tile+(count+15)/16;
    let Some(weights) = qs.get(start_tile*groups*8..end_tile*groups*8) else { return; };
    let Some(scales) = d_f16.get(start_tile*groups*16..end_tile*groups*16) else { return; };
    if CLAIMED.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire).is_err() { return; }
    let header = [v.physical as u32, v.visit as u32, v.pos as u32, op, first as u32,
        count as u32, k as u32, kp as u32, fused as u32, n as u32,
        (fused && scratch.q4_split_active) as u32];
    // Keep the CPU result and live session unchanged even if local capture I/O fails.
    if let Err(e) = save(Path::new(&dir), &header, weights, scales, scratch, &output[first..first+count]) {
        eprintln!("DG NPU capture failed: {e}");
    }
}
