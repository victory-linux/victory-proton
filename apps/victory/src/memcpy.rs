//! `memcpy`, `memmove`, and `memset` of our own, in place of the C runtime's,
//! for every copy and fill of bytes in this program.
//! Under Wine the C runtime's copies end in ntdll's `memcpy`, a loop of one
//! byte at a step (`dlls/ntdll/string.c`): 8 % of the submitting thread's
//! processor time at the clothes shop (anoyarou/VIctory-RDNA4-linux `33ca7a18`).
//! Defined here, in the executable, the linker takes these before the import
//! library's (as for `memcmp` in zocram4cc/victory-linux-perf `202c2f2c4`,
//! DoubleGhosty `d78b9eb5b`); other modules keep their own. Ours is `rep movsb`,
//! which processors with fast short string moves (Zen 3 and later, Ice Lake and
//! later) run at full speed from a few bytes up, and which the compiler cannot
//! turn back into a call of this function.
//!
//! On Windows itself the C runtime's own (`vcruntime140.dll`) is called
//! instead, found once: what runs there is what ran before this file.
//! `VICTORY_OWN_MEMCPY=0` (read here) uses the C runtime's under Wine too.

#[cfg(all(windows, target_arch = "x86_64"))]
type Copy = unsafe extern "C" fn(*mut core::ffi::c_void, *const core::ffi::c_void, usize) -> *mut core::ffi::c_void;
#[cfg(all(windows, target_arch = "x86_64"))]
type Set = unsafe extern "C" fn(*mut core::ffi::c_void, i32, usize) -> *mut core::ffi::c_void;

/// The functions to call: 0 not decided yet, 1 ours, else the address of the
/// C runtime's (`memcpy`, `memmove`, and `memset` each).
#[cfg(all(windows, target_arch = "x86_64"))]
static CHOSEN: [core::sync::atomic::AtomicUsize; 3] = [
    core::sync::atomic::AtomicUsize::new(0),
    core::sync::atomic::AtomicUsize::new(0),
    core::sync::atomic::AtomicUsize::new(0),
];
#[cfg(all(windows, target_arch = "x86_64"))]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleA(name: *const u8) -> *mut core::ffi::c_void;
    fn LoadLibraryA(name: *const u8) -> *mut core::ffi::c_void;
    fn GetProcAddress(module: *mut core::ffi::c_void, name: *const u8) -> usize;
    fn GetEnvironmentVariableA(name: *const u8, buffer: *mut u8, size: u32) -> u32;
}

/// Resolves the target implementation for `which` (0 = `memcpy`, 1 = `memmove`,
/// 2 = `memset`): `1` for our `rep movsb`/`rep stosb` path under Wine unless
/// `refused`, else the address of `vcruntime140.dll`'s export (falling back
/// to `1` if lookup fails). Nothing here copies bytes with this program's
/// `memcpy` (the lookups are the system's code).
#[cfg(all(windows, target_arch = "x86_64"))]
#[cold]
fn resolve(which: usize, refused: bool) -> usize {
    let name: &core::ffi::CStr = match which {
        0 => c"memcpy",
        1 => c"memmove",
        _ => c"memset",
    };
    // SAFETY: plain module and export lookups with NUL-terminated names.
    let runtime = unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        let wine = !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()) != 0;
        if wine && !refused {
            0
        } else {
            let mut module = GetModuleHandleA(c"vcruntime140.dll".as_ptr().cast());
            if module.is_null() {
                module = LoadLibraryA(c"vcruntime140.dll".as_ptr().cast());
            }
            if module.is_null() { 0 } else { GetProcAddress(module, name.as_ptr().cast()) }
        }
    };
    if runtime > 1 { runtime } else { 1 }
}

/// Under Wine (its ntdll exports `wine_get_version`) ours, unless
/// `VICTORY_OWN_MEMCPY=0`; on Windows the C runtime's.
#[cfg(all(windows, target_arch = "x86_64"))]
#[cold]
fn choose(which: usize) -> usize {
    // Mark `1` (inline `rep movsb`/`rep stosb`) provisionally before calling
    // Win32 APIs so any re-entrant call to `memcpy`/`memmove`/`memset` from
    // `mimalloc` init, Wine, or `debug` codegen never recurses infinitely.
    if CHOSEN[which]
        .compare_exchange(
            0,
            1,
            core::sync::atomic::Ordering::AcqRel,
            core::sync::atomic::Ordering::Acquire,
        )
        .is_err()
    {
        return CHOSEN[which].load(core::sync::atomic::Ordering::Acquire);
    }
    let mut value = core::mem::MaybeUninit::<[u8; 4]>::uninit();
    // SAFETY: NUL-terminated environment variable name; `value` holds 4 bytes.
    let n = unsafe { GetEnvironmentVariableA(c"VICTORY_OWN_MEMCPY".as_ptr().cast(), value.as_mut_ptr().cast(), 4) };
    // SAFETY: `n == 1` guarantees `GetEnvironmentVariableA` wrote `value[0]`.
    let refused = n == 1 && unsafe { *value.as_ptr().cast::<u8>() } == b'0';
    let chosen = resolve(which, refused);
    CHOSEN[which].store(chosen, core::sync::atomic::Ordering::Release);
    chosen
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[inline(always)]
fn chosen(which: usize) -> usize {
    match CHOSEN[which].load(core::sync::atomic::Ordering::Acquire) {
        0 => choose(which),
        c => c,
    }
}

/// # Safety
/// `src` is readable for `n` bytes, `dst` is writable for `n` bytes, and the
/// two ranges do not overlap.
#[cfg(all(windows, target_arch = "x86_64"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcpy(dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, n: usize) -> *mut core::ffi::c_void {
    let c = chosen(0);
    if c == 1 {
        // SAFETY: as the caller promised: `n` bytes, not overlapping.
        unsafe { forward(dst, src, n) };
        return dst;
    }
    // SAFETY: the C runtime's `memcpy`, with what the caller passed.
    unsafe { core::mem::transmute::<usize, Copy>(c)(dst, src, n) }
}

/// # Safety
/// `src` is readable for `n` bytes and `dst` is writable for `n` bytes; the
/// ranges may overlap.
#[cfg(all(windows, target_arch = "x86_64"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memmove(dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, n: usize) -> *mut core::ffi::c_void {
    let c = chosen(1);
    if c == 1 {
        // SAFETY: as the caller promised: `n` bytes at each, perhaps overlapping.
        unsafe {
            let diff = (dst as usize).wrapping_sub(src as usize);
            if diff >= n {
                // The destination does not begin inside the source: a forward
                // copy never writes a byte it has still to read.
                forward(dst, src, n);
            } else if diff != 0 {
                backward(dst, src, n);
            }
        }
        return dst;
    }
    // SAFETY: the C runtime's `memmove`, with what the caller passed.
    unsafe { core::mem::transmute::<usize, Copy>(c)(dst, src, n) }
}

/// # Safety
/// `dst` is writable for `n` bytes.
#[cfg(all(windows, target_arch = "x86_64"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memset(dst: *mut core::ffi::c_void, c: i32, n: usize) -> *mut core::ffi::c_void {
    let f = chosen(2);
    if f == 1 {
        // SAFETY: as the caller promised: `dst` is writable for `n` bytes.
        unsafe { fill(dst, c as u8, n) };
        return dst;
    }
    // SAFETY: the C runtime's `memset`, with what the caller passed.
    unsafe { core::mem::transmute::<usize, Set>(f)(dst, c, n) }
}

/// Writes `byte` into `n` bytes at `dst`.
#[cfg(all(windows, target_arch = "x86_64"))]
#[inline(always)]
unsafe fn fill(dst: *mut core::ffi::c_void, byte: u8, n: usize) {
    // SAFETY: the caller's promise; the direction flag is clear, as the ABI
    // guarantees at every call.
    unsafe {
        core::arch::asm!(
            "rep stosb",
            inout("rdi") dst => _,
            in("al") byte,
            inout("rcx") n => _,
            options(nostack, preserves_flags)
        );
    }
}

/// `n` bytes from `src` to `dst`, lowest first.
#[cfg(all(windows, target_arch = "x86_64"))]
#[inline(always)]
unsafe fn forward(dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, n: usize) {
    // SAFETY: the caller's promise; the direction flag is clear, as the ABI
    // guarantees at every call.
    unsafe {
        core::arch::asm!(
            "rep movsb",
            inout("rdi") dst => _,
            inout("rsi") src => _,
            inout("rcx") n => _,
            options(nostack, preserves_flags)
        );
    }
}

/// `n` bytes from `src` to `dst`, highest first (the destination begins
/// inside the source). Rare: plain backward string moves are slow, but right.
#[cfg(all(windows, target_arch = "x86_64"))]
#[inline(never)]
unsafe fn backward(dst: *mut core::ffi::c_void, src: *const core::ffi::c_void, n: usize) {
    if n == 0 {
        return;
    }
    // SAFETY: the caller's promise; the direction flag is set only for this
    // one move and cleared again before returning, as the ABI requires.
    unsafe {
        core::arch::asm!(
            "std",
            "rep movsb",
            "cld",
            inout("rdi") dst.cast::<u8>().add(n - 1) => _,
            inout("rsi") src.cast::<u8>().add(n - 1) => _,
            inout("rcx") n => _,
            options(nostack)
        );
    }
}

#[cfg(all(test, windows, target_arch = "x86_64"))]
mod tests {
    use super::{Copy, Set, backward, chosen, fill, forward, memcpy, memmove, memset, resolve};

    #[test]
    fn copies_match_a_byte_at_a_time() {
        let src: Vec<u8> = (0..4099u32).map(|i| (i * 7 + 3) as u8).collect();
        for n in [0usize, 1, 7, 15, 16, 17, 63, 64, 65, 255, 4096, 4099] {
            for at in [0usize, 1, 3] {
                if at + n > src.len() {
                    continue;
                }
                let mut dst = vec![0xAAu8; n + 8];
                // SAFETY: both buffers hold the bytes copied.
                let ret = unsafe { memcpy(dst.as_mut_ptr().add(2).cast(), src.as_ptr().add(at).cast(), n) };
                assert_eq!(ret, dst.as_mut_ptr().wrapping_add(2).cast(), "memcpy return n={n}");
                assert_eq!(&dst[2..2 + n], &src[at..at + n], "memcpy n={n} at={at}");
                assert!(dst[..2].iter().chain(&dst[2 + n..]).all(|&b| b == 0xAA), "memcpy wrote outside, n={n}");
            }
        }
    }

    #[test]
    fn overlapping_moves_match_copy_within() {
        let cases = [
            (0usize, 1usize, 100usize),
            (1, 0, 100),
            (0, 37, 500),
            (37, 0, 500),
            (5, 5, 10),
            (5, 5, 0),
            (0, 1, 1),
            (1, 0, 1),
            (0, 1, 4097),
            (1, 0, 4097),
            (10, 10 + 127, 128),
            (10 + 127, 10, 128),
            (10, 10 + 128, 128),
            (10 + 128, 10, 128),
        ];
        for (from, to, n) in cases {
            let len = from.max(to) + n + 16;
            let mut a: Vec<u8> = (0..len).map(|i| (i * 13 + 5) as u8).collect();
            let mut b = a.clone();
            b.copy_within(from..from + n, to);
            // SAFETY: both ranges lie inside `a`.
            let ret = unsafe { memmove(a.as_mut_ptr().add(to).cast(), a.as_ptr().add(from).cast(), n) };
            assert_eq!(ret, a.as_mut_ptr().wrapping_add(to).cast(), "memmove return from={from} to={to} n={n}");
            assert_eq!(a, b, "memmove from={from} to={to} n={n}");
        }
    }

    #[test]
    fn forward_and_backward_paths_both_match_reference() {
        let mut buf: Vec<u8> = (0..300u32).map(|i| (i * 11 + 1) as u8).collect();
        let mut want = buf.clone();
        // Forward (dst < src, overlapping):
        want.copy_within(23..223, 7);
        // SAFETY: ranges lie inside `buf`, dst < src.
        unsafe { forward(buf.as_mut_ptr().add(7).cast(), buf.as_ptr().add(23).cast(), 200) };
        assert_eq!(buf, want);
        // Backward (src < dst < src + n, overlapping):
        want.copy_within(7..207, 23);
        // SAFETY: ranges lie inside `buf`, dst > src.
        unsafe { backward(buf.as_mut_ptr().add(23).cast(), buf.as_ptr().add(7).cast(), 200) };
        assert_eq!(buf, want);
        // Zero-length backward is a no-op.
        // SAFETY: zero-length copy.
        unsafe { backward(buf.as_mut_ptr().cast(), buf.as_ptr().cast(), 0) };
        assert_eq!(buf, want);
    }

    #[test]
    fn sets_match_a_byte_at_a_time() {
        const CANARY: u8 = 0xCC;
        for n in [0usize, 1, 7, 15, 16, 17, 63, 64, 65, 255, 4096, 4099] {
            for at in [0usize, 1, 3] {
                for &val in &[0x00i32, 0x5A, 0xFF, 0x1234_00AB] {
                    let mut dst = vec![CANARY; at + n + 8];
                    // SAFETY: `dst[at..at + n]` is writable for `n` bytes.
                    let ret = unsafe { memset(dst.as_mut_ptr().add(at).cast(), val, n) };
                    assert_eq!(ret, dst.as_mut_ptr().wrapping_add(at).cast(), "memset return n={n}");
                    assert!(dst[at..at + n].iter().all(|&b| b == val as u8), "memset n={n} at={at} val={val:#x}");
                    assert!(
                        dst[..at].iter().chain(&dst[at + n..]).all(|&b| b == CANARY),
                        "memset wrote outside, n={n} at={at}"
                    );
                    // Exercise `fill` directly too (independent of env var).
                    dst.fill(CANARY);
                    // SAFETY: as above.
                    unsafe { fill(dst.as_mut_ptr().add(at).cast(), val as u8, n) };
                    assert!(dst[at..at + n].iter().all(|&b| b == val as u8), "fill n={n} at={at}");
                    assert!(dst[..at].iter().chain(&dst[at + n..]).all(|&b| b == CANARY), "fill wrote outside");
                }
            }
        }
    }

    #[test]
    fn own_memcpy_env_and_crt_fallback_resolve_as_expected() {
        let refused = std::env::var_os("VICTORY_OWN_MEMCPY").is_some_and(|v| v == "0");
        assert_eq!(chosen(0), resolve(0, refused));
        assert_eq!(chosen(1), resolve(1, refused));
        assert_eq!(chosen(2), resolve(2, refused));
        if refused {
            assert!(chosen(0) > 1, "VICTORY_OWN_MEMCPY=0 must resolve CRT memcpy");
            assert!(chosen(1) > 1, "VICTORY_OWN_MEMCPY=0 must resolve CRT memmove");
            assert!(chosen(2) > 1, "VICTORY_OWN_MEMCPY=0 must resolve CRT memset");
        } else {
            // SAFETY: plain lookup of ntdll's Wine marker export.
            let wine = unsafe {
                let ntdll = super::GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                !ntdll.is_null() && super::GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()) != 0
            };
            if wine {
                assert_eq!(chosen(0), 1, "expected own memcpy under Wine");
                assert_eq!(chosen(1), 1, "expected own memmove under Wine");
                assert_eq!(chosen(2), 1, "expected own memset under Wine");
            }
        }
        // Regardless of env var, explicit refusal resolves working vcruntime140.dll exports.
        let crt_cpy = resolve(0, true);
        let crt_mov = resolve(1, true);
        let crt_set = resolve(2, true);
        assert!(crt_cpy > 1 && crt_mov > 1 && crt_set > 1, "expected vcruntime140.dll exports");
        let src: Vec<u8> = (0..256u32).map(|i| i as u8).collect();
        let mut dst = vec![0u8; 256];
        // SAFETY: `crt_cpy`, `crt_mov`, and `crt_set` are resolved from `vcruntime140.dll`.
        unsafe {
            let f_cpy: Copy = core::mem::transmute(crt_cpy);
            let f_mov: Copy = core::mem::transmute(crt_mov);
            let f_set: Set = core::mem::transmute(crt_set);
            assert_eq!(f_cpy(dst.as_mut_ptr().cast(), src.as_ptr().cast(), 256), dst.as_mut_ptr().cast());
            assert_eq!(dst, src);
            assert_eq!(f_mov(dst.as_mut_ptr().add(16).cast(), dst.as_ptr().cast(), 200), dst.as_mut_ptr().add(16).cast());
            assert_eq!(&dst[16..216], &src[..200]);
            assert_eq!(f_set(dst.as_mut_ptr().cast(), 0x5A, 64), dst.as_mut_ptr().cast());
            assert!(dst[..64].iter().all(|&b| b == 0x5A));
        }
    }
}
