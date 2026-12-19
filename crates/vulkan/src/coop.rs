//! Native BF16 cooperative matrices are an optional fast path. This is deliberately
//! isolated because ash 0.38 predates VK_KHR_shader_bfloat16. Its pNext structure
//! has the exact C ABI from vulkan_core.h.
use super::device::Instance;
use ash::{vk, Device};

pub const SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mma.spv"));
pub const SHORT_SHADER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mma16.spv"));

#[repr(C)]
struct BfloatFeatures {
    s_type: vk::StructureType,
    next: *mut std::ffi::c_void,
    shader_bfloat16_type: vk::Bool32,
    shader_bfloat16_dot_product: vk::Bool32,
    shader_bfloat16_cooperative_matrix: vk::Bool32,
}
impl BfloatFeatures {
    fn new(val: vk::Bool32) -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1000141000),
            next: std::ptr::null_mut(),
            shader_bfloat16_type: val,
            shader_bfloat16_dot_product: vk::FALSE,
            shader_bfloat16_cooperative_matrix: val,
        }
    }
}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for BfloatFeatures {}
unsafe impl vk::ExtendsDeviceCreateInfo for BfloatFeatures {}

pub unsafe fn available(instance: &Instance, gpu: vk::PhysicalDevice) -> bool {
    let mut capabilities = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    instance.raw.get_physical_device_properties2(
        gpu,
        &mut vk::PhysicalDeviceProperties2::default().push_next(&mut capabilities),
    );
    if !capabilities
        .cooperative_matrix_supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
    {
        return false;
    }
    let mut bf = BfloatFeatures::new(vk::FALSE);
    let mut mat = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
    instance.raw.get_physical_device_features2(
        gpu,
        &mut vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vk12)
            .push_next(&mut mat)
            .push_next(&mut bf),
    );
    if vk12.shader_float16 == 0
        || vk12.vulkan_memory_model == 0
        || mat.cooperative_matrix == 0
        || bf.shader_bfloat16_type == 0
        || bf.shader_bfloat16_cooperative_matrix == 0
    {
        return false;
    }
    has_shape(instance, gpu, vk::ComponentTypeKHR::from_raw(1000141000))
}

pub unsafe fn has_shape(
    instance: &Instance,
    gpu: vk::PhysicalDevice,
    operand: vk::ComponentTypeKHR,
) -> bool {
    let ext = ash::khr::cooperative_matrix::Instance::new(&instance.entry, &instance.raw);
    let Ok(props) = ext.get_physical_device_cooperative_matrix_properties(gpu) else {
        return false;
    };

    props.iter().any(|p| {
        p.scope == vk::ScopeKHR::SUBGROUP
            && p.a_type == operand
            && p.b_type == operand
            && p.c_type == vk::ComponentTypeKHR::FLOAT32
            && p.result_type == vk::ComponentTypeKHR::FLOAT32
            && p.m_size == 16
            && p.n_size == 16
            && p.k_size == 16
            && p.saturating_accumulation == 0
    })
}

pub unsafe fn create(
    instance: &Instance,
    gpu: vk::PhysicalDevice,
    queues: &[vk::DeviceQueueCreateInfo<'_>],
    storage_16bit: bool,
) -> Result<Device, vk::Result> {
    let mut bf = BfloatFeatures::new(vk::TRUE);
    let mut mat =
        vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
    let mut vk11 = vk::PhysicalDeviceVulkan11Features::default()
        .storage_buffer16_bit_access(storage_16bit);
    let mut vk12 = vk::PhysicalDeviceVulkan12Features::default()
        .shader_float16(true)
        .vulkan_memory_model(true);
    let exts = [
        c"VK_KHR_shader_bfloat16".as_ptr(),
        ash::khr::cooperative_matrix::NAME.as_ptr(),
    ];
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(queues)
        .enabled_extension_names(&exts)
        .push_next(&mut vk12)
        .push_next(&mut mat)
        .push_next(&mut bf);
    if storage_16bit {
        info = info.push_next(&mut vk11);
    }
    instance.raw.create_device(gpu, &info, None)
}
