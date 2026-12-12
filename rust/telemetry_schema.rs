//! Kernel Telemetry Schema for Android (eBPF) and Windows (ETW)
//! Unifies low-level OS events into a common zero-copy structure for DuckDB/Arrow ingestion.

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelEventSource {
    AndroidEbpfInput = 1,      // evdev / input_event
    AndroidEbpfMemRead = 2,    // process_vm_readv / ptrace
    WindowsEtwHid = 3,         // Microsoft-Windows-Kernel-HID
    WindowsEtwMemory = 4,      // NtReadVirtualMemory / CreateRemoteThread
    SchedulerSwitch = 5,       // sched_switch / CSwitch
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KernelEvent {
    /// Monotonic timestamp in microseconds (ktime_get_ns / QPC)
    pub timestamp_us: u64,
    /// Session identifier
    pub session_id: u32,
    /// Event origin subsystem
    pub source: KernelEventSource,
    /// Hardware interrupt flag (1 = physical IRQ, 0 = synthetic/injected syscall)
    pub is_hardware_irq: u8,
    /// Inter-arrival delta or memory access payload size (bytes)
    pub metric_value: f64,
}

impl KernelEvent {
    /// Checks structural invariant: input event without physical IRQ in tight window
    pub fn violates_hardware_invariant(&self) -> bool {
        matches!(
            self.source,
            KernelEventSource::AndroidEbpfInput | KernelEventSource::WindowsEtwHid
        ) && self.is_hardware_irq == 0
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn test_zero_copy_abi_layout() {
        // Verifies fixed 24-byte C ABI alignment for eBPF perf/ringbuf & Windows ETW ingestion
        assert_eq!(size_of::<KernelEvent>(), 24);
        assert_eq!(align_of::<KernelEvent>(), 8);
    }

    #[test]
    fn test_neurosymbolic_hardware_invariants() {
        let synthetic_uinput = KernelEvent {
            timestamp_us: 1_000_500,
            session_id: 107,
            source: KernelEventSource::AndroidEbpfInput,
            is_hardware_irq: 0,
            metric_value: 0.0,
        };
        assert!(synthetic_uinput.violates_hardware_invariant());

        let physical_hid = KernelEvent {
            timestamp_us: 1_000_800,
            session_id: 201,
            source: KernelEventSource::WindowsEtwHid,
            is_hardware_irq: 1,
            metric_value: 0.0,
        };
        assert!(!physical_hid.violates_hardware_invariant());
    }
}
