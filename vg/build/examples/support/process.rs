//! What this process has used so far (0 where the platform is not covered).

// Each target that shares this module uses part of it.
#![allow(dead_code)]

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    pub struct Memory {
        pub size: u32,
        pub faults: u32,
        /// Peak working set, working set, four pool figures, page file use and its peak.
        pub values: [usize; 8],
    }

    #[repr(C)]
    #[derive(Default)]
    pub struct Machine {
        pub size: u32,
        pub load: u32,
        /// Physical total and free, then page file and address space.
        pub values: [u64; 7],
    }

    // Crates of two editions include this file, and their styles indent a
    // wrapped return type differently.
    #[rustfmt::skip]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn GetProcessTimes(
            process: *mut c_void,
            created: *mut u64,
            exited: *mut u64,
            kernel: *mut u64,
            user: *mut u64,
        ) -> i32;
        pub fn GlobalMemoryStatusEx(machine: *mut Machine) -> i32;
        pub fn K32GetProcessMemoryInfo(process: *mut c_void, memory: *mut Memory, size: u32)
        -> i32;
    }
}

/// Processor time of every thread together.
pub fn cpu_seconds() -> f64 {
    #[cfg(windows)]
    {
        let (mut a, mut b, mut kernel, mut user) = (0u64, 0u64, 0u64, 0u64);
        // SAFETY: the four pointers are live, and a FILETIME is 8 bytes.
        unsafe {
            sys::GetProcessTimes(
                sys::GetCurrentProcess(),
                &mut a,
                &mut b,
                &mut kernel,
                &mut user,
            )
        };
        (kernel + user) as f64 * 1e-7
    }
    #[cfg(not(windows))]
    0.0
}

/// The most memory the process has committed.
pub fn peak_bytes() -> usize {
    #[cfg(windows)]
    {
        let mut memory = sys::Memory::default();
        let size = std::mem::size_of::<sys::Memory>() as u32;
        memory.size = size;
        // SAFETY: `memory` is live and `size` is its size.
        unsafe { sys::K32GetProcessMemoryInfo(sys::GetCurrentProcess(), &mut memory, size) };
        memory.values[7]
    }
    #[cfg(not(windows))]
    0
}

/// Physical memory nobody uses now, where the platform is covered.
pub fn free_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        let mut machine = sys::Machine {
            size: std::mem::size_of::<sys::Machine>() as u32,
            ..Default::default()
        };
        // SAFETY: `machine` is live and says its size.
        (unsafe { sys::GlobalMemoryStatusEx(&mut machine) } != 0).then_some(machine.values[1])
    }
    #[cfg(not(windows))]
    None
}
