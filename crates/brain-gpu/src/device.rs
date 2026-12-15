//! Metal GPU device management

use metal::{Device, CommandQueue, Library, ComputePipelineState, MTLSize};
use std::path::Path;
use brain_core::BrainError;

/// Lightweight GPU info query — returns (device_name, memory_bytes) without
/// allocating command queues or printing anything.
pub fn gpu_info() -> Option<(String, u64)> {
    let device = Device::system_default()?;
    let name = device.name().to_string();
    let mem = device.recommended_max_working_set_size();
    Some((name, mem))
}

/// GPU Device wrapper - manages Metal resources
pub struct GpuDevice {
    pub device: Device,
    pub command_queue: CommandQueue,
    library: Option<Library>,
}

impl GpuDevice {
    /// Create a new GPU device (uses system default)
    pub fn new() -> Result<Self, BrainError> {
        let gpu = Self::new_quiet()?;
        println!(
            "GPU: {} ({} MB)",
            gpu.device.name(),
            gpu.device.recommended_max_working_set_size() / 1_000_000
        );
        Ok(gpu)
    }

    /// Avoid mixing device details into dialogue output and benchmark rows.
    pub fn new_quiet() -> Result<Self, BrainError> {
        let device = Device::system_default()
            .ok_or_else(|| BrainError::Gpu("No Metal GPU available".into()))?;

        let command_queue = device.new_command_queue();

        Ok(Self {
            device,
            command_queue,
            library: None,
        })
    }

    /// Load shaders from Metal source string
    pub fn load_shaders(&mut self, source: &str) -> Result<(), BrainError> {
        let options = metal::CompileOptions::new();

        let library = self
            .device
            .new_library_with_source(source, &options)
            .map_err(|e| BrainError::ShaderCompilation(e.to_string()))?;

        self.library = Some(library);
        Ok(())
    }

    /// Load shaders from a file
    pub fn load_shaders_from_file(&mut self, path: &Path) -> Result<(), BrainError> {
        let source = std::fs::read_to_string(path)?;
        self.load_shaders(&source)
    }

    /// Get a compute pipeline for a kernel function
    pub fn get_pipeline(&self, function_name: &str) -> Result<ComputePipelineState, BrainError> {
        let library = self
            .library
            .as_ref()
            .ok_or_else(|| BrainError::Gpu("No shader library loaded".into()))?;

        let function = library
            .get_function(function_name, None)
            .map_err(|_| BrainError::KernelNotFound(function_name.into()))?;

        self.device
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| BrainError::Gpu(format!("Pipeline creation failed: {}", e)))
    }

    /// Create a new command buffer
    pub fn new_command_buffer(&self) -> metal::CommandBuffer {
        self.command_queue.new_command_buffer().to_owned()
    }

    /// Calculate optimal thread group size for a pipeline
    pub fn thread_group_size(
        &self,
        pipeline: &ComputePipelineState,
        total_threads: u64,
    ) -> (MTLSize, MTLSize) {
        let max_threads = pipeline.max_total_threads_per_threadgroup();
        let thread_group_size = MTLSize::new(max_threads.min(total_threads), 1, 1);

        let thread_groups = MTLSize::new(
            total_threads.div_ceil(max_threads),
            1,
            1,
        );

        (thread_group_size, thread_groups)
    }

    /// Synchronously wait for all GPU work to complete
    pub fn sync(&self) {
        let cmd = self.new_command_buffer();
        cmd.commit();
        cmd.wait_until_completed();
    }

    /// Get the Metal device
    pub fn metal_device(&self) -> &Device {
        &self.device
    }
}
