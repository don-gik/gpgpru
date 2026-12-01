pub mod linear;

use super::*;

// pub use MemoryLocation::*;

/// Describes where a GPU buffer's memory lives and how the CPU and GPU can access it.
///
/// Under the hood, this maps directly to Vulkan memory heap properties (via `gpu-allocator`).
/// When creating buffers with [`create_buffer`], you'll usually pass the matching tag constants
/// ([`GpuOnly`], [`CpuToGpu`], [`GpuToCpu`], or [`Shared`]) to `.on(...)` so the compiler can
/// encode the location straight into [`GpuBuffer`]'s const-generic parameter.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryLocation {
    /// Device-local VRAM (`DEVICE_LOCAL`). Fastest for GPU shaders, completely invisible to the CPU.
    ///
    /// Use [`read_buffer`] / [`write_buffer`] (DMA) to move data in and out.
    GpuOnly = 0,

    /// Host-visible staging/upload memory (`HOST_VISIBLE | HOST_COHERENT`).
    ///
    /// Optimized for frequent CPU writes that the GPU reads from.
    CpuToGpu = 1,

    /// Host-visible readback memory (`HOST_VISIBLE | HOST_CACHED`).
    ///
    /// Optimized for the GPU writing results that the CPU wants to read back quickly.
    GpuToCpu = 2,

    /// Unified/shared memory (`DEVICE_LOCAL | HOST_VISIBLE` when supported, e.g., ReBAR / Apple Silicon / APUs).
    ///
    /// Gives both the CPU and GPU direct access without explicit staging copies—though
    /// remember you're still responsible for synchronizing reads and writes!
    ///
    /// **This will fallback to [`CpuToGpu`] when hardware is not supported.**
    Shared = 3,
}

impl MemoryLocation {
    /// Converts a raw `u8` tag back into a [`MemoryLocation`].
    ///
    /// Any value outside `0..=2` defaults to [`MemoryLocation::Shared`].
    #[inline(always)]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            0 => Self::GpuOnly,
            1 => Self::CpuToGpu,
            2 => Self::GpuToCpu,
            _ => Self::Shared,
        }
    }

    /// Returns `true` if the CPU can map and write directly to this memory location
    /// ([`MemoryLocation::CpuToGpu`] or [`MemoryLocation::Shared`]).
    #[inline(always)]
    pub const fn is_cpu_writable(self) -> bool {
        matches!(self, Self::CpuToGpu | Self::Shared)
    }

    /// Builds a `gpu-allocator` allocation descriptor matching this memory location.
    pub fn allocation_desc<'a>(
        &self,
        name: &'a str,
        requirements: vk::MemoryRequirements,
    ) -> AllocDesc<'a> {
        match self {
            MemoryLocation::CpuToGpu => AllocDesc::cpu_to_gpu(name, requirements),
            MemoryLocation::GpuOnly => AllocDesc::gpu_only(name, requirements),
            MemoryLocation::GpuToCpu => AllocDesc::gpu_to_cpu(name, requirements),
            MemoryLocation::Shared => AllocDesc::shared(name, requirements),
        }
    }
}

mod private {
    pub trait Sealed {}
    impl Sealed for super::GpuOnly {}
    impl Sealed for super::CpuToGpu {}
    impl Sealed for super::GpuToCpu {}
    impl Sealed for super::Shared {}
}

pub trait Location: private::Sealed + 'static {
    const LOCATION: MemoryLocation;
}

/// Device-local VRAM (`DEVICE_LOCAL`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuOnly;
/// Host-visible staging/upload memory (`HOST_VISIBLE | HOST_COHERENT`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuToGpu;
/// Host-visible readback memory (`HOST_VISIBLE | HOST_CACHED`).
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuToCpu;
/// Unified/shared memory (`DEVICE_LOCAL | HOST_VISIBLE`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Shared;

impl Location for GpuOnly {
    const LOCATION: MemoryLocation = MemoryLocation::GpuOnly;
}
impl Location for CpuToGpu {
    const LOCATION: MemoryLocation = MemoryLocation::CpuToGpu;
}
impl Location for GpuToCpu {
    const LOCATION: MemoryLocation = MemoryLocation::GpuToCpu;
}
impl Location for Shared {
    const LOCATION: MemoryLocation = MemoryLocation::Shared;
}
