use super::*;

impl GarbageManager {
    pub(crate) fn new() -> Self {
        Self {
            pending: SegQueue::new(),
            active: Mutex::new(BinaryHeap::new()),
        }
    }

    pub(crate) fn push(&self, target_timeline: u64, payload: Collectable) {
        self.pending.push(Zombie {
            target_timeline,
            payload: payload,
        });
    }

    pub(crate) fn cleanup(
        &self,
        device: &ash::Device,
        alloc_manager: &AllocationManager,
        page_tracker: &PageTracker,
        current_gpu_timeline: u64,
    ) {
        let mut ready = Vec::new();

        {
            let mut active = self.active.lock();

            // 1. Finished objects
            while let Some(zombie) = self.pending.pop() {
                if zombie.target_timeline <= current_gpu_timeline {
                    ready.push(zombie.payload);
                } else {
                    active.push(Reverse(zombie));
                }
            }

            // 2. Peek fastest target timeline
            while let Some(Reverse(oldest)) = active.peek() {
                if oldest.target_timeline <= current_gpu_timeline {
                    ready.push(active.pop().unwrap().0.payload);
                } else {
                    break;
                }
            }
        } // Mutex guard drop

        for payload in ready {
            payload.dispose(device, alloc_manager, page_tracker);
        }
    }

    pub(crate) unsafe fn destroy(
        &mut self,
        device: &ash::Device,
        alloc_manager: &AllocationManager,
        page_tracker: &PageTracker,
    ) {
        let active = std::mem::take(self.active.get_mut());
        for Reverse(zombie) in active {
            zombie.payload.dispose(device, alloc_manager, page_tracker);
        }

        while let Some(zombie) = self.pending.pop() {
            zombie.payload.dispose(device, alloc_manager, page_tracker);
        }
    }
}
