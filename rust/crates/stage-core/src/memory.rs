const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
pub struct MemoryBudget {
    pub avail_phys_bytes: u64,
    pub avail_commit_bytes: u64,
}

impl MemoryBudget {
    pub fn query() -> Self {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::SystemInformation::{
                GlobalMemoryStatusEx, MEMORYSTATUSEX,
            };
            #[expect(unsafe_code, reason = "Win32 GlobalMemoryStatusEx FFI")]
            // SAFETY: `MEMORYSTATUSEX` is a POD C struct with `dwLength` initialized to its exact size.
            unsafe {
                let mut status: MEMORYSTATUSEX = std::mem::zeroed();
                status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
                if GlobalMemoryStatusEx(&raw mut status) != 0 {
                    return Self {
                        avail_phys_bytes: status.ullAvailPhys,
                        avail_commit_bytes: status.ullAvailPageFile,
                    };
                }
            }
        }
        Self {
            avail_phys_bytes: 8 * GIB,
            avail_commit_bytes: 16 * GIB,
        }
    }

    pub fn effective_available(&self, allow_paging: bool) -> u64 {
        if allow_paging {
            self.avail_commit_bytes
        } else {
            self.avail_phys_bytes.min(self.avail_commit_bytes)
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WorkerBudget {
    pub general_workers: usize,
    pub terrain_workers: usize,
    pub io_workers: usize,
}

impl WorkerBudget {
    /// Compute worker limits for the native Rust pipeline.
    /// Unlike the Python float64 numpy terrain baker (which needed 3 GiB per worker),
    /// our Rust tiled terrain baker uses ~256 MiB per worker, so we can safely saturate
    /// CPU cores while still respecting explicit memory reserves.
    pub fn compute(requested: usize, allow_paging: bool, mem: MemoryBudget) -> Self {
        let cores = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        let terrain_override = std::env::var("WR_TERRAIN_WORKERS")
            .ok()
            .and_then(|val| val.parse::<usize>().ok())
            .filter(|&n| n > 0);
        Self::compute_with_limits(requested, allow_paging, mem, cores, terrain_override)
    }

    fn compute_with_limits(
        requested: usize,
        allow_paging: bool,
        mem: MemoryBudget,
        cores: usize,
        terrain_override: Option<usize>,
    ) -> Self {
        let general = requested.clamp(1, cores.clamp(1, 64));

        let avail = mem.effective_available(allow_paging);
        // Reserve 1 GiB for OS/UI, budget 256 MiB per native Rust terrain tile worker
        let per_worker: u64 = 256 * 1024 * 1024;
        let by_mem = (avail.saturating_sub(GIB) / per_worker).max(1) as usize;

        let mut terrain = general.min(by_mem);
        if let Some(cap) = terrain_override {
            terrain = terrain.min(cap);
        }

        let io = general.clamp(1, 8);
        Self {
            general_workers: general,
            terrain_workers: terrain.max(1),
            io_workers: io,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_available_respects_paging_flag() {
        let mem = MemoryBudget {
            avail_phys_bytes: 4 * GIB,
            avail_commit_bytes: 12 * GIB,
        };
        assert_eq!(mem.effective_available(false), 4 * GIB);
        assert_eq!(mem.effective_available(true), 12 * GIB);

        // When commit is tighter than physical, non-paging must still cap at commit.
        let tight_commit = MemoryBudget {
            avail_phys_bytes: 8 * GIB,
            avail_commit_bytes: 2 * GIB,
        };
        assert_eq!(tight_commit.effective_available(false), 2 * GIB);
    }

    #[test]
    fn worker_budget_clamps_cores_memory_io_and_override() {
        let low_ram = MemoryBudget {
            avail_phys_bytes: GIB + 512 * 1024 * 1024, // 512 MiB above 1 GiB reserve -> 2 workers
            avail_commit_bytes: 10 * GIB,
        };

        // Without paging, terrain workers are memory-capped to 2 even with 16 cores.
        let b_no_page = WorkerBudget::compute_with_limits(16, false, low_ram, 16, None);
        assert_eq!(b_no_page.general_workers, 16);
        assert_eq!(b_no_page.terrain_workers, 2);
        assert_eq!(b_no_page.io_workers, 8);

        // With paging enabled, commit budget unlocks full 16 terrain workers.
        let b_page = WorkerBudget::compute_with_limits(16, true, low_ram, 16, None);
        assert_eq!(b_page.terrain_workers, 16);

        // Explicit terrain override further caps terrain workers.
        let b_override = WorkerBudget::compute_with_limits(16, true, low_ram, 16, Some(3));
        assert_eq!(b_override.terrain_workers, 3);

        // Zero requested and sub-1GiB RAM still guarantee at least 1 worker of each kind.
        let starved = MemoryBudget {
            avail_phys_bytes: 128 * 1024 * 1024,
            avail_commit_bytes: 128 * 1024 * 1024,
        };
        let b_min = WorkerBudget::compute_with_limits(0, false, starved, 8, None);
        assert_eq!(b_min.general_workers, 1);
        assert_eq!(b_min.terrain_workers, 1);
        assert_eq!(b_min.io_workers, 1);

        // General workers never exceed 64 even on huge-core hosts.
        let plenty = MemoryBudget {
            avail_phys_bytes: 64 * GIB,
            avail_commit_bytes: 64 * GIB,
        };
        let b_cap = WorkerBudget::compute_with_limits(128, false, plenty, 128, None);
        assert_eq!(b_cap.general_workers, 64);
        assert_eq!(b_cap.io_workers, 8);
    }
}
