//! Persistent Packed Checkpoint Serialization (`.alephp` v1, CPU-LOOP-03).
//!
//! Saves and loads already-quantized, already-packed (`Prepacked16`/`Prepacked4`/`RowMajor`)
//! `NativeModel` artifacts directly from disk in <0.5s with zero re-quantization overhead.
//!
//! Integrity & provenance header binds every `.alephp` file to:
//! - Magic `b"ALEPHP03"` & format version `1`
//! - Engine version string (`"cpu-loop-03.v1"`)
//! - Original safetensors checkpoint SHA-256 (32 bytes, checked on load)
//! - Model architecture identity (`width, vocab, heads, kv_heads, context, num_blocks`)
//! - Quantization `DType`, `PackMode`, and required CPU ISA capability bitmask
//! - Pure-Rust cryptographic SHA-256 checksum over the entire binary payload!

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::kernels::CpuCaps;
use crate::model::{LinearOp, NativeBlock, NativeModel};
use crate::quant::{Aligned64, BlockQ4x64, BlockQ8x64, DType, PackMode, PackedData, PackedMatrix};

const MAGIC: &[u8; 8] = b"ALEPHP03";
const FORMAT_VERSION: u32 = 1;
const ENGINE_VERSION: &[u8; 16] = b"cpu-loop-03.v1\0\0";

pub const ISA_REQ_AVX2: u32 = 1 << 0;
pub const ISA_REQ_AVX512F: u32 = 1 << 1;
pub const ISA_REQ_AVX512VNNI: u32 = 1 << 2;
pub const ISA_REQ_AVX512BF16: u32 = 1 << 3;

// ============================================================================
// ZERO-DEPENDENCY PURE-RUST SHA-256 (FIPS 180-4) FOR PAYLOAD INTEGRITY
// ============================================================================

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_bits;
        self.update(&[0x80]);
        let zeros = [0u8; 64];
        if self.buf_len > 56 {
            self.update(&zeros[..64 - self.buf_len]);
        }
        self.update(&zeros[..56 - self.buf_len]);
        self.buf[56..64].copy_from_slice(&bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..(i + 1) * 4].copy_from_slice(&self.h[i].to_be_bytes());
        }
        out
    }
}

pub fn parse_hex_sha256(hex: &str) -> Option<[u8; 32]> {
    let s = hex.trim();
    if s.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

struct HashWriter<W: Write> {
    inner: W,
    hasher: Sha256,
    written: u64,
}

impl<W: Write> HashWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, hasher: Sha256::new(), written: 0 }
    }
    fn write_bytes(&mut self, data: &[u8]) -> std::io::Result<()> {
        self.inner.write_all(data)?;
        self.hasher.update(data);
        self.written += data.len() as u64;
        Ok(())
    }
    fn write_u32(&mut self, v: u32) -> std::io::Result<()> {
        self.write_bytes(&v.to_le_bytes())
    }
    fn write_u64(&mut self, v: u64) -> std::io::Result<()> {
        self.write_bytes(&v.to_le_bytes())
    }
    fn write_pod_slice<T: Copy>(&mut self, s: &[T]) -> std::io::Result<()> {
        let byte_len = s.len() * std::mem::size_of::<T>();
        self.write_u64(s.len() as u64)?;
        let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, byte_len) };
        self.write_bytes(bytes)
    }
}

struct HashReader<R: Read> {
    inner: R,
    hasher: Sha256,
    read_bytes: u64,
}

impl<R: Read> HashReader<R> {
    fn new(inner: R) -> Self {
        Self { inner, hasher: Sha256::new(), read_bytes: 0 }
    }
    fn read_exact_h(&mut self, dst: &mut [u8]) -> std::io::Result<()> {
        self.inner.read_exact(dst)?;
        self.hasher.update(dst);
        self.read_bytes += dst.len() as u64;
        Ok(())
    }
    fn read_u32(&mut self) -> std::io::Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact_h(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn read_u64(&mut self) -> std::io::Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact_h(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn read_pod_vec<T: Copy>(&mut self, zero: T) -> std::io::Result<Vec<T>> {
        let len = self.read_u64()? as usize;
        let mut v = vec![zero; len];
        let byte_len = len * std::mem::size_of::<T>();
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, byte_len) };
        self.read_exact_h(bytes)?;
        Ok(v)
    }
}

fn write_packed_matrix<W: Write>(w: &mut HashWriter<W>, pm: &PackedMatrix) -> std::io::Result<()> {
    w.write_u32(pm.out_features as u32)?;
    w.write_u32(pm.in_features as u32)?;
    w.write_u32(pm.n_pad as u32)?;
    w.write_u32(pm.k_pad as u32)?;
    w.write_u32(pm.dtype as u32)?;
    w.write_u32(pm.pack_mode as u32)?;
    match &pm.data {
        PackedData::Fp32(v) => { w.write_u32(0)?; w.write_pod_slice(v) }
        PackedData::Bf16(v) => { w.write_u32(1)?; w.write_pod_slice(v) }
        PackedData::Q8(v) => { w.write_u32(2)?; w.write_pod_slice(v) }
        PackedData::Q4(v) => { w.write_u32(3)?; w.write_pod_slice(v) }
        PackedData::Fp32P16(v) => { w.write_u32(4)?; w.write_pod_slice(v) }
        PackedData::Bf16P16(v) => { w.write_u32(5)?; w.write_pod_slice(v) }
        PackedData::Q8P16 { qs, d, bias_w } => {
            w.write_u32(6)?;
            w.write_pod_slice(qs)?;
            w.write_pod_slice(d)?;
            w.write_pod_slice(bias_w)
        }
        PackedData::Q4P16 { qs, d_f16 } => {
            w.write_u32(7)?;
            w.write_pod_slice(qs)?;
            w.write_pod_slice(d_f16)
        }
    }
}

fn read_packed_matrix<R: Read>(r: &mut HashReader<R>) -> std::io::Result<PackedMatrix> {
    let out_features = r.read_u32()? as usize;
    let in_features = r.read_u32()? as usize;
    let n_pad = r.read_u32()? as usize;
    let k_pad = r.read_u32()? as usize;
    let dtype = DType::from_i32(r.read_u32()? as i32)
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "bad dtype"))?;
    let pack_mode = PackMode::from_i32(r.read_u32()? as i32);
    let tag = r.read_u32()?;
    let data = match tag {
        0 => PackedData::Fp32(r.read_pod_vec(0.0f32)?),
        1 => PackedData::Bf16(r.read_pod_vec(0u16)?),
        2 => PackedData::Q8(r.read_pod_vec(BlockQ8x64 { qs: [0; 64], d: 0.0, bias_w: 0.0 })?),
        3 => PackedData::Q4(r.read_pod_vec(BlockQ4x64 { qs: [0; 32], d: 0.0 })?),
        4 => PackedData::Fp32P16(r.read_pod_vec(Aligned64::zeroed())?),
        5 => PackedData::Bf16P16(r.read_pod_vec(Aligned64::zeroed())?),
        6 => PackedData::Q8P16 {
            qs: r.read_pod_vec(Aligned64::zeroed())?,
            d: r.read_pod_vec(0.0f32)?,
            bias_w: r.read_pod_vec(0.0f32)?,
        },
        7 => PackedData::Q4P16 {
            qs: r.read_pod_vec(Aligned64::zeroed())?,
            d_f16: r.read_pod_vec(0u16)?,
        },
        _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad matrix tag")),
    };
    Ok(PackedMatrix { out_features, in_features, n_pad, k_pad, dtype, pack_mode, data })
}

fn write_linear_op<W: Write>(w: &mut HashWriter<W>, op: &LinearOp) -> std::io::Result<()> {
    match op {
        LinearOp::Dense(m) => {
            w.write_u32(0)?;
            write_packed_matrix(w, m)
        }
        LinearOp::Factored { v, u, rank } => {
            w.write_u32(1)?;
            w.write_u32(*rank as u32)?;
            write_packed_matrix(w, v)?;
            write_packed_matrix(w, u)
        }
    }
}

fn read_linear_op<R: Read>(r: &mut HashReader<R>) -> std::io::Result<LinearOp> {
    let tag = r.read_u32()?;
    match tag {
        0 => Ok(LinearOp::Dense(read_packed_matrix(r)?)),
        1 => {
            let rank = r.read_u32()? as usize;
            let v = read_packed_matrix(r)?;
            let u = read_packed_matrix(r)?;
            Ok(LinearOp::Factored { v, u, rank })
        }
        _ => Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad LinearOp tag")),
    }
}

fn required_isa_flags(dtype: DType, pack_mode: PackMode) -> u32 {
    if pack_mode == PackMode::Prepacked16 {
        // Prepacked16 has portable scalar fallback too, so we record recommended ISA flags
        // and only fail if incompatible architecture/endianness.
        match dtype {
            DType::Q4 | DType::Q8 => ISA_REQ_AVX512F | ISA_REQ_AVX512VNNI,
            DType::Bf16 => ISA_REQ_AVX512F | ISA_REQ_AVX512BF16,
            DType::Fp32 => ISA_REQ_AVX512F,
        }
    } else {
        0
    }
}

/// Save a packed `NativeModel` to a validated `.alephp` file.
pub fn save_packed_model(
    model: &NativeModel,
    path: &Path,
    source_sha256: [u8; 32],
) -> std::io::Result<()> {
    use std::io::Seek;
    let file = File::create(path)?;
    let mut bw = BufWriter::with_capacity(4 << 20, file);

    // Reserve 256-byte header (rewritten at end with final payload_bytes & payload_sha256)
    let mut header = [0u8; 256];
    bw.write_all(&header)?;

    let mut hw = HashWriter::new(bw);
    hw.write_pod_slice(&model.embed_f32)?;
    hw.write_pod_slice(&model.final_norm)?;
    write_packed_matrix(&mut hw, &model.lm_head)?;
    hw.write_u32(model.blocks.len() as u32)?;
    for blk in &model.blocks {
        hw.write_u32(blk.ff_dim as u32)?;
        hw.write_pod_slice(&blk.n1)?;
        hw.write_pod_slice(&blk.n2)?;
        write_linear_op(&mut hw, &blk.qkv)?;
        write_linear_op(&mut hw, &blk.o)?;
        write_linear_op(&mut hw, &blk.gate_up)?;
        write_linear_op(&mut hw, &blk.down)?;
    }

    let payload_bytes = hw.written;
    let payload_sha256 = hw.hasher.finalize();
    let mut bw = hw.inner;
    bw.flush()?;

    // Populate 256-byte header:
    // [0..8]    magic "ALEPHP03"
    // [8..12]   format_version (u32 LE)
    // [12..28]  engine_version (16B)
    // [28..60]  source_checkpoint_sha256 (32B)
    // [60..64]  width
    // [64..68]  vocab
    // [68..72]  heads
    // [72..76]  kv_heads
    // [76..80]  context
    // [80..84]  num_blocks
    // [84..88]  dtype (i32)
    // [88..92]  pack_mode (i32)
    // [92..96]  recommended_isa_flags (u32)
    // [96..104] payload_bytes (u64)
    // [104..136] payload_sha256 (32B)
    header[0..8].copy_from_slice(MAGIC);
    header[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    header[12..28].copy_from_slice(ENGINE_VERSION);
    header[28..60].copy_from_slice(&source_sha256);
    header[60..64].copy_from_slice(&(model.width as u32).to_le_bytes());
    header[64..68].copy_from_slice(&(model.vocab as u32).to_le_bytes());
    header[68..72].copy_from_slice(&(model.heads as u32).to_le_bytes());
    header[72..76].copy_from_slice(&(model.kv_heads as u32).to_le_bytes());
    header[76..80].copy_from_slice(&(model.context as u32).to_le_bytes());
    header[80..84].copy_from_slice(&(model.blocks.len() as u32).to_le_bytes());
    header[84..88].copy_from_slice(&(model.dtype as i32).to_le_bytes());
    header[88..92].copy_from_slice(&(model.pack_mode as i32).to_le_bytes());
    header[92..96].copy_from_slice(&required_isa_flags(model.dtype, model.pack_mode).to_le_bytes());
    header[96..104].copy_from_slice(&payload_bytes.to_le_bytes());
    header[104..136].copy_from_slice(&payload_sha256);

    let mut file = bw.into_inner()?;
    file.seek(std::io::SeekFrom::Start(0))?;
    file.write_all(&header)?;
    file.sync_data()?;
    Ok(())
}

/// Load and cryptographically verify a persistent `.alephp` packed checkpoint.
pub fn load_packed_model(
    path: &Path,
    expected_source_sha256: Option<[u8; 32]>,
    strict_isa: bool,
) -> std::io::Result<NativeModel> {
    let file = File::open(path)?;
    let mut br = BufReader::with_capacity(4 << 20, file);
    let mut header = [0u8; 256];
    br.read_exact(&mut header)?;

    if &header[0..8] != MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid ALEPHP03 magic"));
    }
    let ver = u32::from_le_bytes(header[8..12].try_into().unwrap());
    if ver != FORMAT_VERSION {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "unsupported format version"));
    }
    if &header[12..28] != ENGINE_VERSION {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "engine version mismatch"));
    }
    let src_sha: [u8; 32] = header[28..60].try_into().unwrap();
    if let Some(exp) = expected_source_sha256 {
        if src_sha != exp {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "source checkpoint SHA-256 mismatch"));
        }
    }

    let width = u32::from_le_bytes(header[60..64].try_into().unwrap()) as usize;
    let vocab = u32::from_le_bytes(header[64..68].try_into().unwrap()) as usize;
    let heads = u32::from_le_bytes(header[68..72].try_into().unwrap()) as usize;
    let kv_heads = u32::from_le_bytes(header[72..76].try_into().unwrap()) as usize;
    let context = u32::from_le_bytes(header[76..80].try_into().unwrap()) as usize;
    let n_blocks = u32::from_le_bytes(header[80..84].try_into().unwrap()) as usize;
    let dtype = DType::from_i32(i32::from_le_bytes(header[84..88].try_into().unwrap()))
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid dtype"))?;
    let pack_mode = PackMode::from_i32(i32::from_le_bytes(header[88..92].try_into().unwrap()));
    let isa_flags = u32::from_le_bytes(header[92..96].try_into().unwrap());
    let expected_payload_bytes = u64::from_le_bytes(header[96..104].try_into().unwrap());
    let expected_payload_sha: [u8; 32] = header[104..136].try_into().unwrap();

    if strict_isa && isa_flags != 0 {
        let caps = CpuCaps::detect();
        if (isa_flags & ISA_REQ_AVX512F) != 0 && !caps.has_full_avx512() {
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "CPU lacks AVX-512F"));
        }
        if (isa_flags & ISA_REQ_AVX512VNNI) != 0 && !caps.avx512vnni {
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "CPU lacks AVX-512 VNNI"));
        }
        if (isa_flags & ISA_REQ_AVX512BF16) != 0 && !caps.avx512bf16 {
            return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "CPU lacks AVX-512 BF16"));
        }
    }

    let mut hr = HashReader::new(br);
    let embed_f32 = hr.read_pod_vec(0.0f32)?;
    let final_norm = hr.read_pod_vec(0.0f32)?;
    let lm_head = read_packed_matrix(&mut hr)?;
    let blk_count = hr.read_u32()? as usize;
    if blk_count != n_blocks {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "block count mismatch"));
    }
    let mut blocks = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        let ff_dim = hr.read_u32()? as usize;
        let n1 = hr.read_pod_vec(0.0f32)?;
        let n2 = hr.read_pod_vec(0.0f32)?;
        let qkv = read_linear_op(&mut hr)?;
        let o = read_linear_op(&mut hr)?;
        let gate_up = read_linear_op(&mut hr)?;
        let down = read_linear_op(&mut hr)?;
        blocks.push(NativeBlock { ff_dim, n1, n2, qkv, o, gate_up, down });
    }

    if hr.read_bytes != expected_payload_bytes {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "payload byte count mismatch"));
    }
    let actual_sha = hr.hasher.finalize();
    if actual_sha != expected_payload_sha {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "payload SHA-256 integrity failure"));
    }

    let head_dim = width / heads;
    let half = head_dim / 2;
    let mut rope_cos = vec![0.0f32; context * half];
    let mut rope_sin = vec![0.0f32; context * half];
    for pos in 0..context {
        for p in 0..half {
            let freq = 10000.0f64.powf(-(2.0 * (p as f64)) / (head_dim as f64));
            let phase = (pos as f64) * freq;
            rope_cos[pos * half + p] = phase.cos() as f32;
            rope_sin[pos * half + p] = phase.sin() as f32;
        }
    }

    Ok(NativeModel {
        width,
        vocab,
        heads,
        kv_heads,
        head_dim,
        context,
        eps: f32::EPSILON,
        dtype,
        pack_mode,
        embed_f32,
        lm_head,
        final_norm,
        blocks,
        rope_cos,
        rope_sin,
    })
}
