#pragma once
// What the hardware gate (cli/hardware_check.h) reads of each visible GPU - l0::Context::gpu_infos fills it
// without creating a context. A plain struct, so the gate's rule is testable on any host.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace l0 {
struct GpuInfo {
  uint32_t vendor_id = 0, device_id = 0;   // PCI ids (ze_device_properties_t)
  std::string name;
  uint32_t xe_cores = 0;                   // slices x sub-slices per slice: an Xe2 or Xe3 sub-slice is one Xe-core
  uint32_t eus = 0;
  uint32_t max_clock_mhz = 0;
  uint32_t ip_version = 0;
  uint32_t copy_engines = 0;
  size_t memory_bytes = 0;                 // as Context::memory_bytes(); a B390's is shared_memory_budget of it
  uint32_t guc_version = 0;                // GuC submission interface the xe driver reports, major << 16 | minor << 8 |
                                           // patch; 0 when it could not be read
};
constexpr bool is_d270(uint32_t device_id) { return device_id >= 0x674C && device_id <= 0x6756; }
// The Arc B390: Panther Lake's integrated Xe3 GPU, which uses the system's memory
constexpr bool is_b390(uint32_t device_id) { return device_id == 0xB080; }
// An integrated GPU has no memory of its own: Level Zero reports the host's RAM as the device's. What the host has
// available (MemAvailable, and the driver's pool of freed GPU buffers beside it) already leaves out everything else
// on the machine, so the engine takes all of that.
constexpr size_t shared_memory_budget(size_t device_bytes, size_t host_available) {
  return std::min(device_bytes, host_available);
}
// What the engine plans against once the VRAM limit is given (l0::Context::set_vram_limit): the lesser of the card's
// figure and of the limit. No limit (0) leaves the figure.
constexpr size_t limited_memory(size_t bytes, size_t limit) { return limit != 0 && limit < bytes ? limit : bytes; }
// Whether a card gives right results on kernels built for ocloc device `target`: a D270 and a B390 only on their own
// builds.
constexpr bool runs_build(uint32_t device_id, std::string_view target) {
  if (is_d270(device_id)) return target == "cri";
  if (is_b390(device_id)) return target == "ptl-h";
  return true;
}
}  // namespace l0
