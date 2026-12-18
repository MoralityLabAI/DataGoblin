//! Compare the new tile and host reduction to the unmodified pinned CPU runner.
//! CI stages this file next to the upstream quant.rs and kernels_p16.rs in scratch.
#![allow(dead_code)]
mod quant;
mod kernels_p16;
use quant::{DType, PackMode, PackedData, PackedMatrix, f16_to_f32, quantize_q4_row_raw};
use kernels_p16::{gemm_q4_p16_scalar, gemm_q4_p16_avx512_vnni};

extern "C" {
    fn dg_q4p16_dots(w: *const u8, x: *const i8, out: *mut i32);
    fn dg_q4p16_accumulate(dots: *const i32, d: *const f32, sx: *const f32,
        bx: *const f32, groups: u32, fused: i32, acc: *mut f32);
}

fn next(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    (((*seed >> 8) % 2049) as i32 - 1024) as f32 / 256.0
}

fn main() {
    let simd = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw")
        && std::is_x86_feature_detected!("avx512dq") && std::is_x86_feature_detected!("avx512vl")
        && std::is_x86_feature_detected!("avx512vnni");
    let mut seed = 0x12016u32;
    let (mut scalar_cases, mut simd_cases, mut rows_checked) = (0, 0, 0);
    for k in [64usize, 512, 2048, 2051, 8192, 8960] {
        for n in [16usize, 17, 32] {
            let w: Vec<f32> = (0..k*n).map(|_| next(&mut seed)).collect();
            let m = PackedMatrix::from_f32(&w, n, k, DType::Q4, PackMode::Prepacked16);
            let PackedData::Q4P16 { qs, d_f16 } = &m.data else { panic!("wrong format") };
            let groups = m.k_pad / 64;
            let tiles = m.n_pad / 16;
            let scales: Vec<f32> = d_f16.iter().map(|&h| f16_to_f32(h)).collect();
            for variant in 0..2 {
                let x: Vec<f32> = (0..k).map(|_| if variant == 0 {0.0} else {next(&mut seed)}).collect();
                for use_simd in [false, true] {
                    if use_simd && !simd { continue; }
                    let mut qx = vec![0i8; m.k_pad];
                    let mut sx = vec![0f32; groups];
                    let mut bx = vec![0f32; groups];
                    let mut expected = vec![0f32; n];
                    unsafe {
                        quantize_q4_row_raw(x.as_ptr(), k, m.k_pad, qx.as_mut_ptr(),
                            sx.as_mut_ptr(), bx.as_mut_ptr(), use_simd);
                        if use_simd {
                            gemm_q4_p16_avx512_vnni(qs, d_f16, qx.as_ptr(), sx.as_ptr(), bx.as_ptr(),
                                expected.as_mut_ptr(), 1, n, m.k_pad, 0, tiles);
                        } else {
                            gemm_q4_p16_scalar(qs, d_f16, qx.as_ptr(), sx.as_ptr(), bx.as_ptr(),
                                expected.as_mut_ptr(), 1, n, m.k_pad, 0, tiles);
                        }
                    }
                    let mut got = vec![0f32; n];
                    for rt in 0..tiles {
                        let mut acc = [0f32; 16];
                        for start in (0..groups).step_by(32) {
                            let count = (groups-start).min(32);
                            let mut bytes = [0x88u8; 16384];
                            let mut act = [0i8; 2048];
                            let mut dots = [0i32; 512];
                            for l in 0..count*8 {
                                bytes[l*64..l*64+64].copy_from_slice(&qs[(rt*groups+start)*8+l].0);
                            }
                            act[..count*64].copy_from_slice(&qx[start*64..(start+count)*64]);
                            unsafe {
                                dg_q4p16_dots(bytes.as_ptr(), act.as_ptr(), dots.as_mut_ptr());
                                dg_q4p16_accumulate(dots.as_ptr(), scales.as_ptr().add((rt*groups+start)*16),
                                    sx.as_ptr().add(start), bx.as_ptr().add(start), count as u32,
                                    i32::from(use_simd), acc.as_mut_ptr());
                            }
                            assert!(dots[count*16..].iter().all(|&v| v==0));
                        }
                        let count = (n-rt*16).min(16);
                        got[rt*16..rt*16+count].copy_from_slice(&acc[..count]);
                    }
                    for (r, (a, b)) in got.iter().zip(&expected).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "k={k} n={n} variant={variant} simd={use_simd} row={r}");
                    }
                    rows_checked += n;
                    if use_simd { simd_cases += 1; } else { scalar_cases += 1; }
                }
            }
        }
    }
    println!("PASS: {scalar_cases} scalar cases, {simd_cases} VNNI cases, {rows_checked} bitwise float output checks");
    assert_eq!(scalar_cases, 36);
}
