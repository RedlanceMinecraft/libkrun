use std::io;
use std::sync::{Arc, Mutex};

#[cfg(all(feature = "tee", target_arch = "x86_64"))]
use utils::worker_message::MemoryProperties;
use utils::worker_message::WorkerMessage;

use crossbeam_channel::Receiver;
#[cfg(all(feature = "tee", target_arch = "x86_64"))]
use crossbeam_channel::Sender;
#[cfg(all(feature = "tee", target_arch = "x86_64"))]
use kvm_bindings::{KVM_MEMORY_ATTRIBUTE_PRIVATE, kvm_memory_attributes};
#[cfg(all(feature = "tee", target_arch = "x86_64"))]
use libc::{FALLOC_FL_KEEP_SIZE, FALLOC_FL_PUNCH_HOLE, MADV_DONTNEED, fallocate, madvise};
#[cfg(all(feature = "tee", target_arch = "x86_64"))]
use std::ffi::c_void;
#[cfg(all(feature = "tee", target_arch = "x86_64"))]
use vm_memory::{
    Address, GuestAddress, GuestMemoryRegion, MemoryRegionAddress, guest_memory::GuestMemoryBackend,
};

#[allow(dead_code, unused)]
pub fn start_worker_thread(
    vmm: Arc<Mutex<super::Vmm>>,
    receiver: Receiver<WorkerMessage>,
) -> io::Result<()> {
    let vmm = Arc::downgrade(&vmm);
    std::thread::Builder::new()
        .name("vmm worker".into())
        .spawn(move || {
            #[cfg(target_os = "macos")]
            {
                use crossbeam_channel::RecvTimeoutError;
                use std::time::{Duration, Instant};

                const SCRUB_INTERVAL: Duration = Duration::from_secs(2);
                const FORCED_SCRUB_INTERVAL: Duration = Duration::from_secs(30);
                const SCRUB_GROWTH_THRESHOLD: u64 = 4 << 20;

                let mut last_tick = Instant::now();
                let mut last_forced_scrub = Instant::now();
                let mut last_scrub_fp = super::macos::vstate::current_phys_footprint().unwrap_or(0);
                let mut saw_reclaim = false;

                let maybe_scrub = |guard: &super::Vmm,
                                   last_scrub_fp: &mut u64,
                                   last_forced_scrub: &mut Instant,
                                   saw_reclaim: &mut bool| {
                    let fp = super::macos::vstate::current_phys_footprint();
                    let grew = fp.is_none_or(|cur| {
                        cur >= last_scrub_fp.saturating_add(SCRUB_GROWTH_THRESHOLD)
                    });
                    let forced = last_forced_scrub.elapsed() >= FORCED_SCRUB_INTERVAL;
                    if *saw_reclaim || grew || forced {
                        guard.scrub_host_ptes();
                        *last_scrub_fp = super::macos::vstate::current_phys_footprint()
                            .unwrap_or(fp.unwrap_or(0));
                        *last_forced_scrub = Instant::now();
                        *saw_reclaim = false;
                    } else if let Some(cur) = fp
                        && cur < *last_scrub_fp
                    {
                        *last_scrub_fp = cur;
                    }
                };

                loop {
                    let wait = SCRUB_INTERVAL.saturating_sub(last_tick.elapsed());
                    match receiver.recv_timeout(wait) {
                        Ok(message) => {
                            let Some(vmm) = vmm.upgrade() else {
                                break;
                            };
                            if matches!(message, WorkerMessage::ReclaimMemory(..)) {
                                saw_reclaim = true;
                            }
                            let mut guard = vmm.lock().unwrap();
                            guard.match_worker_message(message);
                            if last_tick.elapsed() >= SCRUB_INTERVAL {
                                maybe_scrub(
                                    &guard,
                                    &mut last_scrub_fp,
                                    &mut last_forced_scrub,
                                    &mut saw_reclaim,
                                );
                                last_tick = Instant::now();
                            }
                        }
                        Err(RecvTimeoutError::Timeout) => {
                            let Some(vmm) = vmm.upgrade() else {
                                break;
                            };
                            let guard = vmm.lock().unwrap();
                            maybe_scrub(
                                &guard,
                                &mut last_scrub_fp,
                                &mut last_forced_scrub,
                                &mut saw_reclaim,
                            );
                            last_tick = Instant::now();
                        }
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                // This ends once every sender is gone, as no message can arrive anymore.
                for message in receiver {
                    let Some(vmm) = vmm.upgrade() else {
                        break;
                    };
                    vmm.lock().unwrap().match_worker_message(message);
                }
            }
        })?;
    Ok(())
}

impl super::Vmm {
    #[allow(dead_code)]
    fn match_worker_message(&mut self, msg: WorkerMessage) {
        match msg {
            #[cfg(target_os = "macos")]
            WorkerMessage::GpuAddMapping(s, h, g, l, w) => self.add_mapping(s, h, g, l, w),
            #[cfg(target_os = "macos")]
            WorkerMessage::GpuRemoveMapping(s, g, l) => self.remove_mapping(s, g, l),
            #[cfg(target_os = "macos")]
            WorkerMessage::ReclaimMemory(s, g, l) => self.reclaim_memory(s, g, l),
            #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
            WorkerMessage::GsiRoute(sender, entries) => {
                let mut routing = kvm_bindings::KvmIrqRouting::new(entries.len()).unwrap();
                let routing_entries = routing.as_mut_slice();
                routing_entries.copy_from_slice(&entries);
                sender
                    .send(self.vm.fd().set_gsi_routing(&routing).is_ok())
                    .unwrap();
            }
            #[cfg(all(target_arch = "x86_64", not(target_os = "windows")))]
            WorkerMessage::IrqLine(sender, irq, active) => {
                sender
                    .send(self.vm.fd().set_irq_line(irq, active).is_ok())
                    .unwrap();
            }
            #[cfg(not(target_os = "windows"))]
            WorkerMessage::ConvertMemory(_sender, _properties) => {
                #[cfg(all(feature = "tee", target_arch = "x86_64"))]
                {
                    self.convert_memory(_sender, _properties);
                }

                #[cfg(not(all(feature = "tee", target_arch = "x86_64")))]
                {
                    let _ = _sender.send(false);
                }
            }
        }
    }

    #[cfg(all(feature = "tee", target_arch = "x86_64"))]
    fn convert_memory(&self, sender: Sender<bool>, properties: MemoryProperties) {
        let Some((guest_memfd, region_start)) = self.kvm_vm().guest_memfd_get(properties.gpa)
        else {
            error!(
                "unable to find KVM guest_memfd for memory region corresponding to GPA 0x{:x}",
                properties.gpa
            );
            sender.send(false).unwrap();
            return;
        };

        let attributes: u64 = if properties.private {
            KVM_MEMORY_ATTRIBUTE_PRIVATE as u64
        } else {
            0
        };

        let attr = kvm_memory_attributes {
            address: properties.gpa,
            size: properties.size,
            attributes,
            flags: 0,
        };

        if self.kvm_vm().fd().set_memory_attributes(attr).is_err() {
            error!(
                "unable to set memory attributes for memory region corresponding to guest address 0x{:x}",
                properties.gpa
            );
            sender.send(false).unwrap();
            return;
        }

        let region = self
            .guest_memory()
            .find_region(GuestAddress(properties.gpa));
        if region.is_none() {
            error!(
                "guest memory region corresponding to GPA 0x{:x} not found",
                properties.gpa
            );
            sender.send(false).unwrap();
            return;
        }

        let offset = properties.gpa - region_start;

        if properties.private {
            let region_addr = MemoryRegionAddress(offset);

            let Ok(host_startaddr) = region.unwrap().get_host_address(region_addr) else {
                error!(
                    "host address corresponding to memory region address 0x{:x} not found",
                    region_addr.raw_value()
                );
                sender.send(false).unwrap();
                return;
            };

            let ret = unsafe {
                madvise(
                    host_startaddr as *mut c_void,
                    properties.size.try_into().unwrap(),
                    MADV_DONTNEED,
                )
            };

            if ret < 0 {
                error!(
                    "unable to advise kernel that memory region corresponding to GPA 0x{:x} will likely not be needed (madvise)",
                    properties.gpa
                );
                sender.send(false).unwrap();
            }
        } else {
            let ret = unsafe {
                fallocate(
                    guest_memfd,
                    FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                    offset as i64,
                    properties.size as i64,
                )
            };

            if ret < 0 {
                error!("unable to allocate space in guest_memfd for shared memory (fallocate)");
                sender.send(false).unwrap();
            }
        }

        sender.send(true).unwrap();
    }
}
