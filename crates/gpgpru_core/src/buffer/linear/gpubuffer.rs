use super::*;
use std::marker::PhantomData;
use std::ops::{Bound, Deref, DerefMut, RangeBounds};
use std::ptr::NonNull;

/// A lightweight, typed view into GPU memory—basically `&[T]`, except the bytes live in VRAM.
///
/// Unlike a normal Rust slice, you can't just index into a `GpuSlice` on the CPU (unless
/// it happens to live in host-visible memory—see [`GpuSlice::try_as_mapped_slice`]).
/// Instead, pass it to your `#[kernel]` functions or hand it to [`read_buffer`] / [`write_buffer`].
///
/// `GpuSlice` is `Copy` and cheap to sub-slice via [`GpuSlice::slice`], using Buffer Device
/// Address (BDA) pointer arithmetic under the hood.
pub struct GpuSlice<'a, T> {
    pub(crate) buffer: vk::Buffer,
    pub(crate) bda: u64,
    pub(crate) size: u64,
    pub(crate) offset: u64,
    pub(crate) mapped_ptr: Option<NonNull<u8>>,
    pub(crate) loc: MemoryLocation,
    pub(crate) trash: Option<BufferTrash>,
    pub(crate) shared: Option<Arc<SharedContext>>,
    _marker: PhantomData<(&'a (), T)>,
}

unsafe impl<'a, T: Send + Sync> Send for GpuSlice<'a, T> {}
unsafe impl<'a, T: Sync> Sync for GpuSlice<'a, T> {}

impl<'a, T> GpuSlice<'a, T> {
    /// Returns the [`MemoryLocation`] where this slice's backing buffer resides.
    #[inline(always)]
    pub const fn loc(&self) -> MemoryLocation {
        self.loc
    }

    /// Returns the 64-bit Vulkan Buffer Device Address (BDA) pointing to the start of this slice.
    ///
    /// Do not use this, this is useless.
    #[inline]
    pub fn bda(&self) -> u64 {
        self.bda
    }

    /// Returns the size of this slice in **bytes** (not element count!).
    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Returns the byte offset of this slice from the start of its underlying `vk::Buffer`.
    #[inline]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Returns the raw Vulkan `vk::Buffer` handle backing this slice.
    ///
    /// Yeah, this is also useless for most cases.
    #[inline]
    pub fn vk_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Returns `true` if this slice is mapped to CPU-accessible address space (e.g., [`Shared`], [`CpuToGpu`], [`GpuToCpu`]).
    #[inline]
    pub fn is_host_visible(&self) -> bool {
        self.mapped_ptr.is_some()
    }

    /// Creates a sub-slice viewing a subrange of elements (e.g., `slice.slice(10..20)`).
    ///
    /// Note that `range` is indexed by **elements of `T`**, not raw bytes.
    ///
    /// # Panics
    ///
    /// Panics if the requested element range goes out of bounds of the current slice.
    pub fn slice<R: RangeBounds<u64>>(&self, range: R) -> GpuSlice<'_, T> {
        let elem_size = std::mem::size_of::<T>() as u64;
        let start = match range.start_bound() {
            Bound::Included(&s) => s.checked_mul(elem_size).expect("GpuSlice start overflow"),
            Bound::Excluded(&s) => s
                .checked_add(1)
                .and_then(|s| s.checked_mul(elem_size))
                .expect("GpuSlice start overflow"),
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&e) => e
                .checked_add(1)
                .and_then(|e| e.checked_mul(elem_size))
                .expect("GpuSlice end overflow"),
            Bound::Excluded(&e) => e.checked_mul(elem_size).expect("GpuSlice end overflow"),
            Bound::Unbounded => self.size,
        };

        assert!(
            start <= end && end <= self.size,
            "GpuSlice range out of bounds"
        );

        GpuSlice {
            buffer: self.buffer,
            bda: self.bda + start,
            size: end - start,
            offset: self.offset + start,
            mapped_ptr: self
                .mapped_ptr
                .map(|ptr| unsafe { NonNull::new_unchecked(ptr.as_ptr().add(start as usize)) }),
            loc: self.loc,
            trash: None,
            shared: self.shared.clone(),
            _marker: PhantomData,
        }
    }

    /// Returns a copy of this `GpuSlice` view.
    #[inline]
    pub fn as_slice(&self) -> GpuSlice<'_, T> {
        GpuSlice {
            buffer: self.buffer,
            bda: self.bda,
            size: self.size,
            offset: self.offset,
            mapped_ptr: self.mapped_ptr,
            loc: self.loc,
            trash: None,
            shared: self.shared.clone(),
            _marker: PhantomData,
        }
    }

    /// Directly exposes the underlying memory as a standard CPU slice `&[T]`, if host-mapped.
    ///
    /// Returns `None` if the buffer lives in [`GpuOnly`] memory (nice try, CPU).
    /// Make sure the GPU has actually finished writing to this memory before reading!
    #[inline]
    pub fn try_as_mapped_slice(&self) -> Option<&[T]> {
        let ptr = self.mapped_ptr?;
        let elem_size = std::mem::size_of::<T>();
        let count = if elem_size == 0 {
            0
        } else {
            (self.size as usize) / elem_size
        };
        Some(unsafe { std::slice::from_raw_parts(ptr.as_ptr() as *const T, count) })
    }

    /// Directly exposes the underlying memory as a mutable CPU slice `&mut [T]`, if host-mapped.
    ///
    /// Returns `None` if the buffer lives in [`GpuOnly`] memory.
    /// Beware of data races if the GPU is currently touching this buffer!
    #[inline]
    pub unsafe fn try_as_mut_slice(&mut self) -> Option<&mut [T]> {
        let ptr = self.mapped_ptr?;
        let elem_size = std::mem::size_of::<T>();
        let count = if elem_size == 0 {
            0
        } else {
            (self.size as usize) / elem_size
        };
        Some(unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr() as *mut T, count) })
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn clone(&self) -> GpuSlice<'_, T> {
        GpuSlice {
            buffer: self.buffer,
            bda: self.bda,
            size: self.size,
            offset: self.offset,
            mapped_ptr: self.mapped_ptr,
            loc: self.loc,
            trash: None,
            shared: self.shared.clone(),
            _marker: PhantomData,
        }
    }
}

impl<'a, T> Drop for GpuSlice<'a, T> {
    #[inline]
    fn drop(&mut self) {
        if let (Some(trash), Some(shared)) = (self.trash.take(), self.shared.take()) {
            let target_timeline = shared
                .page_tracker
                .get_last_access_epoch(trash.bda, trash.size);

            shared.gc.push(target_timeline, Collectable::Buffer(trash));
        }
    }
}

/// An owned allocation of GPU memory—the VRAM equivalent of a `Vec<T>` or `Box<[T]>`.
///
/// Created via [`create_buffer`], `GpuBuffer` owns the underlying Vulkan buffer and memory
/// allocation. It automatically dereferences to [`GpuSlice<T>`], so you can pass `&buf`
/// or `&mut buf` straight into any `#[kernel]` function.
///
/// # Safe Destruction (No Use-After-Free)
///
/// Dropping a `GpuBuffer` won't immediately yank the rug out from under an in-flight GPU kernel.
/// Instead, it hands the allocation over to an internal garbage collector, which waits until
/// the GPU's timeline semaphore passes the buffer's last recorded access before freeing the VRAM.
///
/// # Type Parameters
///
/// - `T`: The element type stored in the buffer.
/// - `L`: A type-level tag encoding the [`MemoryLocation`] (defaults to [`GpuOnly`]).
pub struct GpuBuffer<T, L: Location = GpuOnly> {
    inner: GpuSlice<'static, T>,
    marker: PhantomData<L>,
}

unsafe impl<T: Send, L: Location> Send for GpuBuffer<T, L> {}
unsafe impl<T: Sync, L: Location> Sync for GpuBuffer<T, L> {}

impl<T, L: Location> GpuBuffer<T, L> {
    pub(crate) fn new(
        buffer: vk::Buffer,
        allocation: Option<Allocation>,
        device_address: u64,
        size: u64,
        shared: Arc<SharedContext>,
    ) -> Self {
        let mapped_ptr = allocation
            .as_ref()
            .and_then(|a| a.mapped_ptr())
            .map(|ptr| ptr.cast());

        let trash = allocation.map(|allocation| BufferTrash {
            buffer,
            allocation,
            bda: device_address,
            size,
        });

        Self {
            inner: GpuSlice {
                buffer,
                bda: device_address,
                size,
                offset: 0,
                mapped_ptr,
                loc: L::LOCATION,
                trash,
                shared: Some(shared),
                _marker: PhantomData,
            },
            marker: PhantomData,
        }
    }

    /// Directly exposes the underlying memory as a mutable CPU slice `&mut [T]`, if host-mapped.
    ///
    /// Returns `None` if the buffer lives in [`GpuOnly`] memory.
    /// Beware of data races if the GPU is currently touching this buffer!
    #[inline]
    pub fn try_as_mut_slice(&mut self) -> Option<&mut [T]> {
        unsafe { self.inner.try_as_mut_slice() }
    }
}

impl<T, L: Location> Deref for GpuBuffer<T, L> {
    type Target = GpuSlice<'static, T>;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<T, L: Location> DerefMut for GpuBuffer<T, L> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}
