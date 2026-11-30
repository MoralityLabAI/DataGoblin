//! One-shot shadow and exact-verified full projection callback.
const MAX_FULL_ROWS: usize = 32768;
const MAX_PACKED_BYTES: usize = 32 * 1024 * 1024;
use std::cell::Cell;
use std::ffi::c_void;
use crate::kernels::{CpuCaps, IsaMode, LinearScratch};
use crate::model::LinearOp;
use crate::quant::PackedData;

#[repr(C)]
pub struct Request {
    pub abi_version: u32,
    pub struct_bytes: u32,
    pub physical: u32,
    pub visit: u32,
    pub position: u32,
    pub op: u32,
    pub first_row: u32,
    pub rows: u32,
    pub cols: u32,
    pub k_pad: u32,
    pub full_rows: u32,
    pub fused: u32,
    pub split_active: u32,
    pub weights: *const u8,
    pub scales: *const u16,
    pub qx: *const i8,
    pub sx: *const f32,
    pub bx: *const f32,
}
type Callback = unsafe extern "C" fn(*const Request, *mut f32, usize) -> i32;
#[derive(Clone, Copy)]
struct Arm {
    session: usize, physical: usize, visit: usize, pos: usize, op: u32,
    first: usize, cb: Callback, status: i32, full: bool,
}
#[derive(Clone, Copy)]
struct Visit { session: usize, physical: usize, visit: usize, pos: usize }
thread_local! {
    static ARMED: Cell<Option<Arm>> = const { Cell::new(None) };
    static VISIT: Cell<Option<Visit>> = const { Cell::new(None) };
}
pub struct Guard(Option<Visit>);
impl Drop for Guard { fn drop(&mut self) { VISIT.with(|v| v.set(self.0)); } }
pub fn enter(session: usize, physical: usize, visit: usize, pos: usize, eligible: bool) -> Guard {
    let selected = eligible && ARMED.with(|a| a.get().is_some_and(|x| x.session == session && x.status == 1));
    Guard(VISIT.with(|v| v.replace(if selected { Some(Visit { session, physical, visit, pos }) } else { None })))
}

// Arm and finish must be called on the same thread as ordinary session_advance.
// The caller keeps session and callback alive until finish; no callback reentry.
#[no_mangle]
pub extern "C" fn dg_npu_shadow_arm(session: *const c_void, physical: u32, visit: u32,
    pos: u32, op: u32, first: u32, cb: Option<Callback>) -> i32 {
    arm(session, physical, visit, pos, op, first, cb, false)
}

// Separate opt-in API for full verified substitution (ABI version 1).
#[no_mangle]
pub extern "C" fn dg_npu_verified_arm(session: *const c_void, physical: u32, visit: u32,
    pos: u32, op: u32, first: u32, cb: Option<Callback>) -> i32 {
    arm(session, physical, visit, pos, op, first, cb, true)
}

fn arm(session: *const c_void, physical: u32, visit: u32, pos: u32, op: u32,
    first: u32, cb: Option<Callback>, full: bool) -> i32 {
    let Some(cb) = cb else { return -2; };
    if session.is_null() || !(op == 1 || op == 2) || first % 16 != 0 || (full && first != 0) {
        return -2;
    }
    ARMED.with(|a| {
        if a.get().is_some() { return -1; }
        a.set(Some(Arm { session: session as usize, physical: physical as usize, visit: visit as usize,
            pos: pos as usize, op, first: first as usize, cb, status: 1, full }));
        0
    })
}
// 0 slice parity; 1 selector never reached; 2 full verified commit; -1 unarmed/wrong session;
// -2 unsupported input; -3 callback failure; -4 bit mismatch; -5 callback active.
#[no_mangle]
pub extern "C" fn dg_npu_shadow_finish(session: *const c_void) -> i32 {
    ARMED.with(|a| {
        let Some(x) = a.get() else { return -1; };
        if x.session != session as usize { return -1; }
        if x.status == -5 { return -5; }
        a.set(None);
        x.status
    })
}
fn set_status(status: i32) {
    ARMED.with(|a| { if let Some(mut x) = a.get() { x.status = status; a.set(Some(x)); } });
}
pub fn observe(op: u32, linear: &LinearOp, scratch: &LinearScratch, output: &mut [f32],
    rows: usize, isa: IsaMode, caps: CpuCaps) {
    let Some(v) = VISIT.with(Cell::get) else { return; };
    let Some(a) = ARMED.with(Cell::get) else { return; };
    if a.status != 1 || a.session != v.session || a.physical != v.physical || a.visit != v.visit
        || a.pos != v.pos || a.op != op { return; }
    // Claim once before validation and mark failures explicitly.
    set_status(-2);
    if rows != 1 { return; }
    let LinearOp::Dense(w) = linear else { return; };
    let PackedData::Q4P16 { qs, d_f16 } = &w.data else { return; };
    let (n, k, kp) = (w.out_features, w.in_features, w.k_pad);
    if a.first >= n || n > u32::MAX as usize || k == 0 || k > 16384 || kp != (k+63)/64*64
        || output.len() != n || scratch.act_q4.qx.len() != kp || scratch.act_q4.sx.len() != kp/64
        || scratch.act_q4.bias_x.len() != kp/64 { return; }
    let eff = caps.resolve(isa);
    let fused = eff == IsaMode::Avx512 && caps.avx512vnni;
    if !fused && isa == IsaMode::Avx2 && eff == IsaMode::Avx2 { return; }
    let count = if a.full { n } else { (n-a.first).min(32) };
    let padded = (count+15)/16*16;
    // Bound all native pointer extents before exposing them to the callback.
    if a.full && (n > MAX_FULL_ROWS || padded*kp/2 + padded*(kp/64)*2 > MAX_PACKED_BYTES) {
        return;
    }
    let expected = &output[a.first..a.first+count];
    if expected.iter().any(|x| !x.is_finite()) { return; }
    let groups = kp/64;
    let begin = a.first/16;
    let end = begin+(count+15)/16;
    let Some(weights) = qs.get(begin*groups*8..end*groups*8) else { return; };
    let Some(scales) = d_f16.get(begin*groups*16..end*groups*16) else { return; };
    let req = Request { abi_version: u32::from(a.full), struct_bytes: std::mem::size_of::<Request>() as u32,
        physical: v.physical as u32, visit: v.visit as u32, position: v.pos as u32, op,
        first_row: a.first as u32, rows: count as u32, cols: k as u32, k_pad: kp as u32,
        full_rows: n as u32, fused: fused as u32, split_active: (fused && scratch.q4_split_active) as u32,
        weights: weights.as_ptr().cast(), scales: scales.as_ptr(), qx: scratch.act_q4.qx.as_ptr(),
        sx: scratch.act_q4.sx.as_ptr(), bx: scratch.act_q4.bias_x.as_ptr() };
    // Only this private candidate buffer is writable by the callback.
    let mut candidate = vec![f32::NAN; count];
    set_status(-5);
    let rc = unsafe { (a.cb)(&req, candidate.as_mut_ptr(), count) };
    if rc != 0 {
        set_status(-3);
    } else if candidate.iter().zip(expected).any(|(x,y)| !x.is_finite() || x.to_bits() != y.to_bits()) {
        set_status(-4);
    } else if a.full {
        // Single commit after every output was checked; no partial writes.
        output.copy_from_slice(&candidate);
        set_status(2);
    } else {
        set_status(0);
    }
}
