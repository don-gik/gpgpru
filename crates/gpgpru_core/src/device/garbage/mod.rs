mod manager;

use super::*;
use crate::buffer::linear::BufferTrash;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub(crate) trait Dispose {
    fn dispose(
        self,
        device: &LogicalDevice,
        allocator: &AllocationManager,
        page_tracker: &PageTracker,
    );
}

pub(crate) enum Collectable {
    Buffer(BufferTrash),
    QueryPool(QueryPoolTrash),
}

impl Collectable {
    #[inline(always)]
    pub(crate) fn dispose(
        self,
        device: &LogicalDevice,
        allocator: &AllocationManager,
        page_tracker: &PageTracker,
    ) {
        match self {
            Self::Buffer(trash) => trash.dispose(device, allocator, page_tracker),
            Self::QueryPool(trash) => trash.dispose(device, allocator, page_tracker),
        }
    }
}

pub(crate) struct Zombie {
    pub(crate) target_timeline: u64,
    pub(crate) payload: Collectable,
}

impl PartialEq for Zombie {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.target_timeline == other.target_timeline
    }
}

impl Eq for Zombie {}

impl PartialOrd for Zombie {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Zombie {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.target_timeline.cmp(&other.target_timeline)
    }
}

pub struct GarbageManager {
    pending: SegQueue<Zombie>,
    active: Mutex<BinaryHeap<Reverse<Zombie>>>,
}
