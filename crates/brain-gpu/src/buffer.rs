//! Type-safe GPU buffer abstraction

use metal::{Buffer, Device, MTLResourceOptions};
use std::marker::PhantomData;
use bytemuck::{Pod, Zeroable};

/// GPU Buffer - stores data on the GPU with CPU-visible shared memory
pub struct GpuBuffer<T: Pod + Zeroable> {
    pub buffer: Buffer,
    pub count: usize,
    _marker: PhantomData<T>,
}

impl<T: Pod + Zeroable> GpuBuffer<T> {
    /// Create a new GPU buffer with the given size
    pub fn new(device: &Device, count: usize) -> Self {
        let size = count * std::mem::size_of::<T>();
        let buffer = device.new_buffer(size as u64, MTLResourceOptions::StorageModeShared);

        Self {
            buffer,
            count,
            _marker: PhantomData,
        }
    }

    /// Create a GPU buffer from a slice of data
    pub fn from_slice(device: &Device, data: &[T]) -> Self {
        let buffer = device.new_buffer_with_data(
            data.as_ptr() as *const _,
            std::mem::size_of_val(data) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        Self {
            buffer,
            count: data.len(),
            _marker: PhantomData,
        }
    }

    /// Create a buffer filled with a single value
    pub fn filled(device: &Device, count: usize, value: T) -> Self
    where
        T: Clone,
    {
        let data: Vec<T> = vec![value; count];
        Self::from_slice(device, &data)
    }

    /// Create a buffer filled with zeros
    pub fn zeros(device: &Device, count: usize) -> Self {
        let data: Vec<T> = vec![T::zeroed(); count];
        Self::from_slice(device, &data)
    }

    /// Read buffer contents back to CPU
    pub fn read(&self) -> Vec<T> {
        let ptr = self.buffer.contents() as *const T;
        let slice = unsafe { std::slice::from_raw_parts(ptr, self.count) };
        slice.to_vec()
    }

    /// Write data to the buffer
    pub fn write(&self, data: &[T]) {
        assert!(data.len() <= self.count, "Data exceeds buffer size");
        let ptr = self.buffer.contents() as *mut T;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
        }
    }

    /// Get a mutable slice to the buffer contents.
    ///
    /// # Safety rationale
    /// Metal shared buffers are CPU-GPU visible memory. The buffer contents pointer
    /// is inherently mutable from Metal's perspective. We take `&self` because the
    /// GpuBuffer is a wrapper around Metal's Buffer which provides interior mutability
    /// for its contents (similar to Cell/RefCell patterns).
    #[allow(clippy::mut_from_ref)]
    pub fn as_mut_slice(&self) -> &mut [T] {
        let ptr = self.buffer.contents() as *mut T;
        unsafe { std::slice::from_raw_parts_mut(ptr, self.count) }
    }

    /// Get a slice to the buffer contents
    pub fn as_slice(&self) -> &[T] {
        let ptr = self.buffer.contents() as *const T;
        unsafe { std::slice::from_raw_parts(ptr, self.count) }
    }

    /// Set a single element
    pub fn set(&self, index: usize, value: T) {
        assert!(index < self.count, "Index out of bounds");
        let ptr = self.buffer.contents() as *mut T;
        unsafe {
            *ptr.add(index) = value;
        }
    }

    /// Get a single element
    pub fn get(&self, index: usize) -> T {
        assert!(index < self.count, "Index out of bounds");
        let ptr = self.buffer.contents() as *const T;
        unsafe { *ptr.add(index) }
    }

    /// Fill buffer with a value
    pub fn fill(&self, value: T)
    where
        T: Clone,
    {
        let slice = self.as_mut_slice();
        for item in slice.iter_mut() {
            *item = value;
        }
    }

    /// Sum all elements (CPU-side)
    pub fn sum(&self) -> T
    where
        T: std::iter::Sum + Copy,
    {
        self.as_slice().iter().copied().sum()
    }

    /// Count non-zero elements
    pub fn count_nonzero(&self) -> usize
    where
        T: PartialEq + Default,
    {
        self.as_slice()
            .iter()
            .filter(|&&x| x != T::default())
            .count()
    }

    /// Get the Metal buffer reference
    pub fn metal_buffer(&self) -> &Buffer {
        &self.buffer
    }
}

// Convenience type aliases
pub type GpuBufferF32 = GpuBuffer<f32>;
pub type GpuBufferU32 = GpuBuffer<u32>;
pub type GpuBufferI32 = GpuBuffer<i32>;
