// What the sized option structs promise a host built against another version of the library. No GPU needed.
use flyhigh::{
    fh_abi_version, fh_last_error, fh_pacer_create, fh_pacer_options_default, fh_pacer_options_init,
    fh_session_options_init, fh_set_gpu_priority, FhEngineOptions, FhOptions, FhPacerOptions, FhSessionOptions,
    FhStreamOptions, FhWarpOptions,
};
use std::ffi::{c_char, CStr};
use std::mem::{offset_of, size_of};

#[test]
fn the_header_states_the_library_abi() {
    let header = include_str!("../include/flyhigh.h");
    let define = |name: &str| {
        let prefix = format!("#define {name} ");
        header.lines().find_map(|l| l.strip_prefix(prefix.as_str())).and_then(|v| v.trim().parse::<u32>().ok())
    };
    let (mut major, mut minor) = (0, 0);
    unsafe { fh_abi_version(&mut major, &mut minor) };
    assert_eq!((define("FH_ABI_MAJOR"), define("FH_ABI_MINOR")), (Some(major), Some(minor)));
}

#[test]
fn init_writes_no_byte_past_the_size_it_is_given() {
    let mut buf = [u64::MAX; size_of::<FhSessionOptions>() / 8 + 2];
    let size = 12;
    assert_eq!(unsafe { fh_session_options_init(buf.as_mut_ptr() as *mut FhSessionOptions, size, 1920, 1080) }, 0);
    let bytes: Vec<u8> = buf.iter().flat_map(|w| w.to_ne_bytes()).collect();
    let word = |i: usize| u32::from_ne_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    assert_eq!((word(0), word(1), word(2)), (12, 1920, 1080));
    assert!(bytes[size..].iter().all(|&b| b == 0xFF));
}

#[test]
fn init_refuses_a_size_it_does_not_know() {
    let mut o = fh_pacer_options_default();
    let full = size_of::<FhPacerOptions>();
    for size in [0, 3, full + 1] {
        assert_eq!(unsafe { fh_pacer_options_init(&mut o, size) }, -1, "size {size}");
    }
    o.size = 0;
    assert_eq!(unsafe { fh_pacer_options_init(&mut o, full) }, 0);
    assert_eq!(o.size as usize, full);
}

#[test]
fn create_refuses_a_struct_newer_than_the_library() {
    #[repr(C)]
    struct Newer {
        known: FhPacerOptions,
        added: u64,
    }
    let mut newer = Newer { known: fh_pacer_options_default(), added: 1 };
    newer.known.size = size_of::<Newer>() as u32;
    assert!(unsafe { fh_pacer_create(&newer.known) }.is_null());
    let message = unsafe { CStr::from_ptr(fh_last_error()) }.to_string_lossy().into_owned();
    assert!(message.contains(&format!("options of {} bytes", size_of::<Newer>())), "{message}");
    assert_eq!(newer.added, 1);
}

#[test]
fn no_options_struct_ends_in_padding() {
    // a field appended later lands at the old size; in tail padding it would read an older host's garbage
    macro_rules! ends_at {
        ($t:ty, $last:ident, $lt:ty) => {
            assert_eq!(size_of::<$t>(), offset_of!($t, $last) + size_of::<$lt>(), stringify!($t))
        };
    }
    ends_at!(FhEngineOptions, dxc_path, *const c_char);
    ends_at!(FhSessionOptions, contrail, u32);
    ends_at!(FhStreamOptions, outputs, u32);
    ends_at!(FhPacerOptions, spread, f64);
    ends_at!(FhOptions, contrail, u32);
    ends_at!(FhWarpOptions, reserved, u32);
}

#[test]
fn the_gpu_priority_is_set_on_windows_and_refused_when_unknown() {
    assert_eq!(fh_set_gpu_priority(0), if cfg!(windows) { 1 } else { 0 });
    assert_eq!(fh_set_gpu_priority(7), -1);
    let message = unsafe { CStr::from_ptr(fh_last_error()) }.to_string_lossy().into_owned();
    assert!(message.contains("unknown GPU priority 7"), "{message}");
}
