use anyhow::{Context, Result};
use ash::{vk, Entry};

#[repr(C)]
pub(super) struct MixedFloatDotProductFeaturesValve {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    shader_mixed_float_dot_product_float16_acc_float32: vk::Bool32,
    shader_mixed_float_dot_product_float16_acc_float16: vk::Bool32,
    shader_mixed_float_dot_product_bfloat16_acc: vk::Bool32,
    shader_mixed_float_dot_product_float8_acc_float32: vk::Bool32,
}

impl MixedFloatDotProductFeaturesValve {
    pub(super) fn new(float16_acc_float32: vk::Bool32) -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1000673000),
            p_next: std::ptr::null_mut(),
            shader_mixed_float_dot_product_float16_acc_float32: float16_acc_float32,
            shader_mixed_float_dot_product_float16_acc_float16: vk::FALSE,
            shader_mixed_float_dot_product_bfloat16_acc: vk::FALSE,
            shader_mixed_float_dot_product_float8_acc_float32: vk::FALSE,
        }
    }
}

unsafe impl vk::TaggedStructure for MixedFloatDotProductFeaturesValve {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1000673000);
}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for MixedFloatDotProductFeaturesValve {}
unsafe impl vk::ExtendsDeviceCreateInfo for MixedFloatDotProductFeaturesValve {}

pub(super) struct Instance {
    pub entry: Entry,
    pub raw: ash::Instance,
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { self.raw.destroy_instance(None) }
    }
}

impl Instance {
    pub fn new() -> Result<Self> {
        unsafe {
            let entry = Entry::load().context("cannot load Vulkan driver")?;
            let version = entry
                .try_enumerate_instance_version()?
                .unwrap_or(vk::API_VERSION_1_0);
            anyhow::ensure!(
                version >= vk::API_VERSION_1_1,
                "Vulkan 1.1 or newer required"
            );
            let app = vk::ApplicationInfo::default()
                .application_name(c"irodori")
                .api_version(version.min(vk::API_VERSION_1_3));
            let raw = entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?;
            Ok(Self { entry, raw })
        }
    }

    pub fn adapters(&self) -> Result<Vec<Adapter>> {
        let instance = &self.raw;
        let mut list = Vec::new();
        unsafe {
            for gpu in instance.enumerate_physical_devices()? {
                let props = instance.get_physical_device_properties(gpu);
                if props.api_version < vk::API_VERSION_1_1
                    || props.device_type == vk::PhysicalDeviceType::CPU
                {
                    continue;
                }
                let families = instance.get_physical_device_queue_family_properties(gpu);
                let Some((family, queue)) = families
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .min_by_key(|(_, f)| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                else {
                    continue;
                };
                let extensions = instance.enumerate_device_extension_properties(gpu)?;
                let supported = |name: &str| {
                    extensions.iter().any(|x| {
                        x.extension_name_as_c_str()
                            .is_ok_and(|s| s.to_bytes() == name.as_bytes())
                    })
                };
                let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
                instance.get_physical_device_properties2(
                    gpu,
                    &mut vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup),
                );
                let (storage_16bit, shader_fp16, shader_int8) =
                    if props.api_version >= vk::API_VERSION_1_2 {
                        let mut vk11 = vk::PhysicalDeviceVulkan11Features::default();
                        let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
                        instance.get_physical_device_features2(
                            gpu,
                            &mut vk::PhysicalDeviceFeatures2::default()
                                .push_next(&mut vk11)
                                .push_next(&mut vk12),
                        );
                        (
                            vk11.storage_buffer16_bit_access != 0,
                            vk12.shader_float16 != 0,
                            vk12.shader_int8 != 0,
                        )
                    } else {
                        let mut storage16 = vk::PhysicalDevice16BitStorageFeatures::default();
                        let mut float16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
                        let mut features =
                            vk::PhysicalDeviceFeatures2::default().push_next(&mut storage16);
                        let has_f16_ext = supported("VK_KHR_shader_float16_int8");
                        if has_f16_ext {
                            features = features.push_next(&mut float16);
                        }
                        instance.get_physical_device_features2(gpu, &mut features);
                        (
                            storage16.storage_buffer16_bit_access != 0,
                            has_f16_ext && float16.shader_float16 != 0,
                            has_f16_ext && float16.shader_int8 != 0,
                        )
                    };
                let native_fp16 = storage_16bit
                    && shader_fp16
                    && std::env::var_os("IRO_VULKAN_NO_NATIVE_FP16").is_none();
                let fp16_dot2 = if native_fp16
                    && supported("VK_VALVE_shader_mixed_float_dot_product")
                    && std::env::var_os("IRO_VULKAN_NO_FP16_DOT2").is_none()
                {
                    let mut dot2 = MixedFloatDotProductFeaturesValve::new(vk::FALSE);
                    instance.get_physical_device_features2(
                        gpu,
                        &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut dot2),
                    );
                    dot2.shader_mixed_float_dot_product_float16_acc_float32 != 0
                } else {
                    false
                };
                let mem = instance.get_physical_device_memory_properties(gpu);
                let bytes: u64 = mem
                    .memory_heaps_as_slice()
                    .iter()
                    .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                    .map(|h| h.size)
                    .sum();
                let name = props.device_name_as_c_str()?.to_string_lossy().into_owned();
                let mma = !super::coop::SHADER.is_empty()
                    && props.api_version >= vk::API_VERSION_1_2
                    && subgroup.subgroup_size == 32
                    && subgroup
                        .supported_stages
                        .contains(vk::ShaderStageFlags::COMPUTE)
                    && subgroup
                        .supported_operations
                        .contains(vk::SubgroupFeatureFlags::BASIC)
                    && supported("VK_KHR_shader_bfloat16")
                    && supported("VK_KHR_cooperative_matrix")
                    && super::coop::available(self, gpu);
                let fp16_mma = supported("VK_KHR_cooperative_matrix")
                    && super::coop::has_shape(self, gpu, vk::ComponentTypeKHR::FLOAT16);
                let info = format!("{name} · Vulkan {}.{} · {} MiB · subgroup {} · FP16 {} · BF16 ext {} · cooperative matrix ext {} · BF16 MMA {mma}",
                    vk::api_version_major(props.api_version),vk::api_version_minor(props.api_version), bytes>>20,
                    subgroup.subgroup_size, shader_fp16,supported("VK_KHR_shader_bfloat16"),supported("VK_KHR_cooperative_matrix"));
                if std::env::var("IRO_VULKAN_CAPS").as_deref() == Ok("1") {
                    eprintln!(
                        "vk_pci vendor={:#06x} device={:#06x}",
                        props.vendor_id, props.device_id
                    );
                    eprintln!("vk_caps {info} family={family} timestamp_bits={} ns_per_tick={} shared_limit={} max_storage={} subgroup_ops={:?} native_fp16={native_fp16} fp16_dot2={fp16_dot2} mma={mma} fp16_mma={fp16_mma}", queue.timestamp_valid_bits, props.limits.timestamp_period, props.limits.max_compute_shared_memory_size, props.limits.max_storage_buffer_range, subgroup.supported_operations);
                    for name in [
                        "VK_KHR_cooperative_matrix",
                        "VK_NV_cooperative_matrix2",
                        "VK_KHR_shader_bfloat16",
                        "VK_KHR_shader_float16_int8",
                        "VK_KHR_subgroup_size_control",
                        "VK_EXT_subgroup_size_control",
                        "VK_KHR_buffer_device_address",
                        "VK_KHR_synchronization2",
                        "VK_KHR_performance_query",
                        "VK_EXT_memory_budget",
                    ] {
                        eprintln!("vk_extension {name} advertised={}", supported(name));
                    }
                    let mut size = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
                    let mut address = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
                    let mut sync = vk::PhysicalDeviceSynchronization2Features::default();
                    let mut query = vk::PhysicalDevicePerformanceQueryFeaturesKHR::default();
                    let mut features = vk::PhysicalDeviceFeatures2::default();
                    if props.api_version >= vk::API_VERSION_1_3
                        || supported("VK_EXT_subgroup_size_control")
                    {
                        features = features.push_next(&mut size);
                    }
                    if props.api_version >= vk::API_VERSION_1_2
                        || supported("VK_KHR_buffer_device_address")
                    {
                        features = features.push_next(&mut address);
                    }
                    if props.api_version >= vk::API_VERSION_1_3
                        || supported("VK_KHR_synchronization2")
                    {
                        features = features.push_next(&mut sync);
                    }
                    if supported("VK_KHR_performance_query") {
                        features = features.push_next(&mut query);
                    }
                    instance.get_physical_device_features2(gpu, &mut features);
                    eprintln!("vk_features subgroupSizeControl={} bufferDeviceAddress={} synchronization2={} performanceCounterQueryPools={} shaderFloat16={} shaderInt8={} storageBuffer16BitAccess={} maxComputeSharedMemorySize={} native_fp16={} fp16_dot2={} mma={} fp16_mma={}",
                        size.subgroup_size_control,address.buffer_device_address,sync.synchronization2,query.performance_counter_query_pools,u32::from(shader_fp16),u32::from(shader_int8),u32::from(storage_16bit),props.limits.max_compute_shared_memory_size,native_fp16,fp16_dot2,mma,fp16_mma);
                    if supported("VK_KHR_cooperative_matrix") {
                        let ext =
                            ash::khr::cooperative_matrix::Instance::new(&self.entry, instance);
                        match ext.get_physical_device_cooperative_matrix_properties(gpu) {
                            Ok(mats) => {
                                for mat in mats {
                                    let kind = |ty: vk::ComponentTypeKHR| {
                                        if ty.as_raw() == 1000141000 {
                                            "BF16".to_string()
                                        } else {
                                            format!("{ty:?}")
                                        }
                                    };
                                    eprintln!("vk_matrix {:?} {}x{}x{} A={} B={} C={} result={} saturating={}",mat.scope, mat.m_size,mat.n_size,mat.k_size,kind(mat.a_type),kind(mat.b_type),kind(mat.c_type),kind(mat.result_type),mat.saturating_accumulation);
                                }
                            }
                            Err(err) => eprintln!("vk_matrix unavailable {err}"),
                        }
                    }
                }
                list.push(Adapter {
                    // Only this non-MMA adapter has passed replay and shape tests.
                    // These kernels use shared memory, never subgroup shuffles.
                    raptor: props.vendor_id == 0x8086
                        && props.device_id == 0xa788
                        && !mma
                        && subgroup.subgroup_size == 32
                        && props.limits.max_compute_shared_memory_size >= 16 * 17 * 4
                        && props.limits.max_compute_work_group_invocations >= 128
                        && props.limits.max_storage_buffer_range >= 32 * 1024 * 1024,
                    nvidia32: props.vendor_id == 0x10de && subgroup.subgroup_size == 32,
                    timestamp_bits: queue.timestamp_valid_bits,
                    // Intel RaptorLake-S advertises SHUFFLE but fails a
                    // numerical QK test on this kernel. Keep the portable
                    // path on devices outside the validated vendor family.
                    shuffle: props.vendor_id == 0x10de
                        && subgroup.subgroup_size == 32
                        && subgroup
                            .supported_stages
                            .contains(vk::ShaderStageFlags::COMPUTE)
                        && subgroup
                            .supported_operations
                            .contains(vk::SubgroupFeatureFlags::SHUFFLE)
                        && std::env::var_os("IRO_VULKAN_NO_SHUFFLE").is_none(),
                    gpu,
                    family: family as u32,
                    props,
                    mem,
                    info,
                    bytes,
                    mma,
                    storage_16bit,
                    shader_fp16,
                    native_fp16,
                    fp16_dot2,
                    has_budget: supported("VK_EXT_memory_budget"),
                });
            }
        }
        list.sort_by_key(|a| {
            (
                a.props.device_type != vk::PhysicalDeviceType::DISCRETE_GPU,
                std::cmp::Reverse(a.bytes),
            )
        });
        Ok(list)
    }
}

pub(super) struct Adapter {
    pub nvidia32: bool,
    pub raptor: bool,
    pub timestamp_bits: u32,
    pub shuffle: bool,
    has_budget: bool,
    pub mma: bool,
    pub storage_16bit: bool,
    pub shader_fp16: bool,
    pub native_fp16: bool,
    pub fp16_dot2: bool,
    pub gpu: vk::PhysicalDevice,
    pub family: u32,
    pub props: vk::PhysicalDeviceProperties,
    pub mem: vk::PhysicalDeviceMemoryProperties,
    pub info: String,
    bytes: u64,
}

impl Adapter {
    // Enable verified kernels by default only on the NVIDIA subgroup family.
    pub fn preferred(&self, key: &str) -> bool {
        match std::env::var(key) {
            Ok(value) => value == "1",
            Err(_) => self.nvidia32,
        }
    }
    /// Driver's process-local usage estimate and dynamic budget. On UMA this
    /// includes shared system memory from the device-local heap.
    pub fn budget(&self, instance: &Instance) -> Option<(usize, usize)> {
        if !self.has_budget {
            return None;
        }
        let mut ext = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        unsafe {
            instance.raw.get_physical_device_memory_properties2(
                self.gpu,
                &mut vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut ext),
            );
        }
        let mut used = 0;
        let mut budget = 0;
        for (i, heap) in self.mem.memory_heaps_as_slice().iter().enumerate() {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                used += ext.heap_usage[i] as usize;
                budget += ext.heap_budget[i] as usize;
            }
        }
        Some((used, budget))
    }
}

pub fn devices() -> Result<Vec<String>> {
    Ok(Instance::new()?
        .adapters()?
        .into_iter()
        .map(|a| a.info)
        .collect())
}
