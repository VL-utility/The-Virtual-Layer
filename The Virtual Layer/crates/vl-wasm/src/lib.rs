//! Import-free `wasm32-unknown-unknown` nucleus (`WebAssembly.Module.imports(mod).length === 0`).
//! Contains zero host syscalls, zero WASI imports, and deterministic linear-memory scratch exports.

#![cfg_attr(target_arch = "wasm32", no_std)]

#[cfg(target_arch = "wasm32")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SCRATCH_CAPACITY: usize = 65536;

static mut SCRATCH_IN: [u8; SCRATCH_CAPACITY] = [0u8; SCRATCH_CAPACITY];
static mut SCRATCH_OUT: [u8; 64] = [0u8; 64];
// Separate work memory keeps the existing 64-byte SHA-256 output contract intact.
static mut SCRATCH_RULE90_TMP: [u8; SCRATCH_CAPACITY] = [0u8; SCRATCH_CAPACITY];

#[no_mangle]
pub extern "C" fn vl_wasm_scratch_in_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(SCRATCH_IN) as *mut u8
}

#[no_mangle]
pub extern "C" fn vl_wasm_scratch_out_ptr() -> *mut u8 {
    core::ptr::addr_of_mut!(SCRATCH_OUT) as *mut u8
}

/// Navigate periodic-ring Rule 90 in place over the first `n_cells` bytes of
/// `SCRATCH_IN`, using `SCRATCH_RULE90_TMP` as the alternate work vector.
///
/// The initial and final state occupy the same scratch-in region. Every cell
/// must be exactly 0 or 1. The kernel uses the characteristic-two identity
/// `(S + S^-1)^(2^k) = S^(2^k) + S^(-2^k)` and therefore performs
/// `O(popcount(steps) * n_cells)` XOR operations.
///
/// Return codes:
/// - `0`: success;
/// - `-1`: empty or oversized ring;
/// - `-2`: input contains a byte other than 0 or 1.
///
/// # Safety
///
/// The function is intended for single-threaded WebAssembly linear-memory
/// execution. The host must not access either scratch region concurrently.
#[no_mangle]
pub extern "C" fn vl_wasm_rule90_navigate_u8(n_cells: u32, steps: u64) -> i32 {
    let n = n_cells as usize;
    if n == 0 || n > SCRATCH_CAPACITY {
        return -1;
    }

    unsafe {
        let input = core::ptr::addr_of_mut!(SCRATCH_IN).cast::<u8>();
        let temporary = core::ptr::addr_of_mut!(SCRATCH_RULE90_TMP).cast::<u8>();

        // Validate the complete input before mutating it.
        let mut index = 0usize;
        while index < n {
            if *input.add(index) > 1 {
                return -2;
            }
            index += 1;
        }

        let mut current_is_input = true;
        let mut remaining = steps;
        let mut shift = 1usize % n;

        while remaining != 0 {
            if (remaining & 1) != 0 {
                let (source, destination) = if current_is_input {
                    (input as *const u8, temporary)
                } else {
                    (temporary as *const u8, input)
                };

                let mut cell = 0usize;
                while cell < n {
                    let left = if cell >= shift {
                        cell - shift
                    } else {
                        cell + n - shift
                    };
                    let right = if cell + shift < n {
                        cell + shift
                    } else {
                        cell + shift - n
                    };
                    *destination.add(cell) = *source.add(left) ^ *source.add(right);
                    cell += 1;
                }
                current_is_input = !current_is_input;
            }

            remaining >>= 1;
            if remaining != 0 {
                shift = (shift * 2) % n;
            }
        }

        // The public contract always returns the result in SCRATCH_IN.
        if !current_is_input {
            core::ptr::copy_nonoverlapping(temporary, input, n);
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn vl_wasm_k3_eval(op: u32, a: u32, b: u32) -> u32 {
    if a > 2 || (op != 0 && b > 2) {
        return 255;
    }
    match op {
        0 => 2 - a,
        1 => {
            if a < b {
                a
            } else {
                b
            }
        }
        2 => {
            if a > b {
                a
            } else {
                b
            }
        }
        _ => 255,
    }
}

#[no_mangle]
pub extern "C" fn vl_wasm_lcg_jump_u64(a: u64, c: u64, modulus: u64, x0: u64, steps: u64) -> u64 {
    if modulus < 2 {
        return 0;
    }
    let m = modulus as u128;
    let mut acc_a: u128 = 1;
    let mut acc_b: u128 = 0;
    let mut cur_a: u128 = (a as u128) % m;
    let mut cur_b: u128 = (c as u128) % m;
    let mut n = steps;
    while n > 0 {
        if (n & 1) == 1 {
            acc_a = (cur_a * acc_a) % m;
            acc_b = (cur_a * acc_b + cur_b) % m;
        }
        cur_b = (cur_a * cur_b + cur_b) % m;
        cur_a = (cur_a * cur_a) % m;
        n >>= 1;
    }
    ((acc_a * ((x0 as u128) % m) + acc_b) % m) as u64
}

#[no_mangle]
pub extern "C" fn vl_wasm_reversible_shear_u32(x: u32, k: u32, steps: i64) -> i64 {
    if (k & 0xFFFF) != 0 {
        return -2;
    }
    let low = (x & 0xFFFF) as u64;
    let cube = low.wrapping_mul(low).wrapping_mul(low) & 0xFFFF_FFFF;
    let steps_mod = (steps as i128).rem_euclid(1i128 << 32) as u64;
    let total_k = (k as u64).wrapping_mul(steps_mod) & 0xFFFF_FFFF;
    let delta = total_k.wrapping_mul(cube) & 0xFFFF_FFFF;
    ((x as u64).wrapping_add(delta) as u32) as i64
}

/// Compute the FIPS 180-4 SHA-256 digest of the first `len` bytes (`len <= 65536`)
/// in `SCRATCH_IN` and write the 32-byte big-endian digest into `SCRATCH_OUT`.
///
/// # Safety
///
/// Must be called within single-threaded WebAssembly linear-memory execution while no
/// concurrent mutable references to `SCRATCH_IN` or `SCRATCH_OUT` exist.
#[no_mangle]
pub unsafe extern "C" fn vl_wasm_sha256(len: usize) -> i32 {
    if len > 65536 {
        return -1;
    }
    let data = core::slice::from_raw_parts(core::ptr::addr_of!(SCRATCH_IN) as *const u8, len);
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut blk = [0u8; 64];
    let mut pos = 0usize;
    while pos + 64 <= len {
        blk.copy_from_slice(&data[pos..pos + 64]);
        compress(&mut h, &blk);
        pos += 64;
    }
    let rem = len - pos;
    blk.fill(0);
    blk[..rem].copy_from_slice(&data[pos..len]);
    blk[rem] = 0x80;
    if rem + 1 > 56 {
        compress(&mut h, &blk);
        blk.fill(0);
    }
    let bit_len = (len as u64).wrapping_mul(8);
    blk[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &blk);

    let out = core::slice::from_raw_parts_mut(core::ptr::addr_of_mut!(SCRATCH_OUT) as *mut u8, 32);
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    0
}

#[inline]
fn compress(h: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    let mut i = 0usize;
    while i < 16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
        i += 1;
    }
    while i < 64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
        i += 1;
    }
    let mut a = h[0];
    let mut b = h[1];
    let mut c = h[2];
    let mut d = h[3];
    let mut e = h[4];
    let mut f = h[5];
    let mut g = h[6];
    let mut hh = h[7];
    let mut j = 0usize;
    while j < 64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = hh
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[j])
            .wrapping_add(w[j]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
        j += 1;
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}


#[cfg(test)]
mod rule90_wasm_tests {
    use super::*;
    use std::sync::Mutex;
    use std::vec::Vec;

    static SCRATCH_LOCK: Mutex<()> = Mutex::new(());

    fn stepwise(cells: &[u8], steps: usize) -> Vec<u8> {
        let mut current = cells.to_vec();
        for _ in 0..steps {
            let n = current.len();
            let mut next = vec![0u8; n];
            for index in 0..n {
                next[index] = current[(index + n - 1) % n]
                    ^ current[(index + 1) % n];
            }
            current = next;
        }
        current
    }

    #[test]
    fn periodic_rule90_matches_stepwise_reference_and_preserves_old_sha_buffer() {
        let _guard = SCRATCH_LOCK.lock().unwrap();
        let cases: &[(&[u8], usize)] = &[
            (&[1], 0),
            (&[1], 1),
            (&[1, 0], 1),
            (&[1, 0, 0, 0, 0], 1),
            (&[0, 0, 1, 0, 0], 7),
            (&[1, 0, 1, 1, 0, 0, 1, 0], 31),
            (&[1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0], 127),
        ];
        for &(initial, steps) in cases {
            unsafe {
                let input = core::ptr::addr_of_mut!(SCRATCH_IN).cast::<u8>();
                core::ptr::copy_nonoverlapping(initial.as_ptr(), input, initial.len());
            }
            assert_eq!(
                vl_wasm_rule90_navigate_u8(initial.len() as u32, steps as u64),
                0
            );
            let actual = unsafe {
                let input = core::ptr::addr_of!(SCRATCH_IN).cast::<u8>();
                core::slice::from_raw_parts(input, initial.len()).to_vec()
            };
            assert_eq!(actual, stepwise(initial, steps));
        }

        // The Rule 90 scratch extension does not resize or repurpose the
        // existing 64-byte SHA output buffer.
        assert_eq!(core::mem::size_of_val(unsafe { &SCRATCH_OUT }), 64);
    }

    #[test]
    fn periodic_rule90_rejects_invalid_inputs_without_mutation() {
        let _guard = SCRATCH_LOCK.lock().unwrap();
        assert_eq!(vl_wasm_rule90_navigate_u8(0, 1), -1);
        assert_eq!(vl_wasm_rule90_navigate_u8(65537, 1), -1);

        unsafe {
            let input = core::ptr::addr_of_mut!(SCRATCH_IN).cast::<u8>();
            *input.add(0) = 1;
            *input.add(1) = 2;
        }
        assert_eq!(vl_wasm_rule90_navigate_u8(2, 1), -2);
        let actual = unsafe {
            let input = core::ptr::addr_of!(SCRATCH_IN).cast::<u8>();
            core::slice::from_raw_parts(input, 2).to_vec()
        };
        assert_eq!(actual, [1, 2]);
    }
}
