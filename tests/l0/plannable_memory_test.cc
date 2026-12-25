// What the engine plans against is l0::Context::memory_bytes(): every plan, fit check and memory line asks it. Two
// things have to hold. It is one figure with the hardware gate's (l0::Context::gpu_infos). And it is read once, when
// the gate first asks, and does not change while the engine runs: what the engine takes changes what the host has
// available, and the plan was built on the earlier figure. On a B390, whose memory is the host's, the figure is all
// the host had available, the driver's pool of freed GPU buffers beside it (/proc/meminfo's GPUReclaim: TTM
// serves a new buffer from those pages first); on a card with memory of its own it is the device's.
//
// Checked: 8 GiB of the host's memory are taken before the first question, so that on a B390 the figure is the
// device's or the host's, whichever is less, to the GiB; on a B390 a pool this test makes, a child's 4 GiB of device
// memory freed by its exit before the gate is asked, is in the figure; the gate's figure and the context's are one;
// the 8 GiB given back, what the host has available rises and both figures stay as they were.
//
// What it covers: memory_bytes() as the device's memory alone - on a B390 the figure is the device's, not the
// host's; the pool left out of the figure - on a B390 the figure is the host's available memory alone; MemAvailable
// read at each question instead of once - the figure rises with the 8 GiB given back. No kernel and no checkpoint.
// The host's own memory is what changes the figure, not device memory held: a device allocation is served from the
// driver's pool of freed ones when it holds one of the same kind, and then changes nothing.
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "l0/error.h"
#include "l0/gpu_info.h"
#include "l0/memory.h"
#include "l0/virtual_memory.h"

namespace {
// A /proc/meminfo line's figure for `key` in bytes, read on its own: the expected figures below do not come through
// the engine's reader of the file (l0::meminfo_kib).
size_t meminfo_bytes(const char* key) {
  std::ifstream f("/proc/meminfo");
  const std::string prefix = std::string(key) + ':';
  for (std::string line; std::getline(f, line);)
    if (line.starts_with(prefix)) return size_t(std::strtoull(line.c_str() + prefix.size(), nullptr, 10)) * 1024;
  return 0;
}

// The memory the device reports (zeDeviceGetMemoryProperties, summed): on a B390 the host's whole RAM.
size_t reported_memory(ze_device_handle_t dev) {
  uint32_t n = 0;
  ZE_CHECK(zeDeviceGetMemoryProperties(dev, &n, nullptr));
  std::vector<ze_device_memory_properties_t> props(n);
  for (auto& p : props) p.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
  if (n) ZE_CHECK(zeDeviceGetMemoryProperties(dev, &n, props.data()));
  size_t total = 0;
  for (const auto& p : props) total += p.totalSize;
  return total;
}

// `bytes` of the host's memory, written to a page at a time: no longer available to the host while it is held.
std::vector<uint8_t> take_host_memory(size_t bytes) {
  std::vector<uint8_t> host(bytes);
  for (size_t i = 0; i < host.size(); i += 4096) host[i] = 1;
  return host;
}

constexpr size_t kGib = size_t(1) << 30;
}  // namespace

int main() {
  // The engine's reader gives its figure in KiB: checked against this test's on a line that does not move.
  CHECK_EQ(l0::meminfo_kib("MemTotal") << 10, meminfo_bytes("MemTotal"));
  // A host with less than 12 GiB to spare cannot give the 8 GiB taken below and keep running.
  const size_t spare = meminfo_bytes("MemAvailable");
  if (spare < size_t(12) << 30) {
    std::printf("SKIP: %.1f GiB of the host's memory available; this test takes 8 GiB of it\n", spare / 1e9);
    return 77;
  }
  // A pool for the gate to count, made the way an earlier run makes one: a child process takes 4 GiB of device memory
  // and exits. (Freed inside a process, a buffer stays that process's to reuse: the pool does not grow.) The fork
  // comes before this process has opened the card. On a card with memory of its own the figure is the device's and
  // the pool is none of the test's concern.
  const size_t pool0 = meminfo_bytes("GPUReclaim");
  const pid_t child = fork();
  CHECK(child >= 0);
  if (child == 0) {
    l0::Context c(0);
    l0::Mem taken_by_child(c, l0::MemKind::Device, size_t(4) << 30);
    std::_Exit(0);
  }
  int status = 0;
  CHECK_EQ(waitpid(child, &status, 0), child);
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  size_t pool_made = meminfo_bytes("GPUReclaim");
  // The pages land in it as the child is reaped: a moment, then 4 GiB of them.
  for (int i = 0; i < 40 && pool_made < pool0 + (size_t(4) << 30); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    pool_made = meminfo_bytes("GPUReclaim");
  }
  l0::Context ctx(0);
  // Taken before the engine is asked anything, so that on a B390 "what the host has available" is a figure of this
  // test's making: 8 GiB below what the machine has to spare.
  const size_t taken = size_t(8) << 30;
  std::vector<uint8_t> held = take_host_memory(taken);
  const size_t available = meminfo_bytes("MemAvailable");

  const std::vector<l0::GpuInfo> gpus = l0::Context::gpu_infos();   // the gate, asked first, as in the CLIs
  CHECK(!gpus.empty());
  const bool b390 = l0::is_b390(gpus[0].device_id);
  // The pool and what the host has available, read as the gate returned: the figure was made of them at that moment.
  const size_t pool = meminfo_bytes("GPUReclaim");
  const size_t available_gate = meminfo_bytes("MemAvailable");
  const size_t reported = reported_memory(ctx.device());
  const size_t asked = ctx.memory_bytes();
  // On a B390, the device's or the host's available memory with the driver's pool beside it, whichever is less.
  const size_t expected = b390 ? l0::shared_memory_budget(reported, available_gate + pool) : reported;
  std::printf("the driver's pool: %.3f GB before, %.3f GB once a child that took 4 GiB of device memory has\n"
              "exited, %.3f GB as the gate returned; the host has %.3f GB available before the gate and %.3f GB as it\n"
              "returned\n",
              pool0 / 1e9, pool_made / 1e9, pool / 1e9, available / 1e9, available_gate / 1e9);
  std::printf("the device reports %.3f GB, the host has %.3f GB available and %.3f GB in the driver's pool; the\n"
              "engine plans against %.3f GB%s\n",
              reported / 1e9, available_gate / 1e9, pool / 1e9, asked / 1e9, b390 ? " (a B390)" : "");
  // The premise, a B390: with the 8 GiB taken, the host has a few GiB less available than the device reports, pool
  // and all, so the two rules give figures more than the tolerance apart.
  if (b390) CHECK(reported > available_gate + pool + 2 * kGib);
  // What the device reports, or on a B390 the host's available memory, whichever is less. To the GiB: the two
  // readings of MemAvailable are not one instant.
  const size_t off = asked > expected ? asked - expected : expected - asked;
  CHECK(off <= kGib);
  // One figure for the gate and for the plans.
  CHECK_EQ(asked, gpus[0].memory_bytes);
  // The pool is in the figure: with 4 GiB of it there, the figure is 3 GiB more than the host's available memory alone.
  if (b390 && pool >= 4 * kGib) CHECK(asked > available_gate + (size_t(3) << 30));

  // The 8 GiB given back: the host has more available, and both figures are as they were.
  std::vector<uint8_t>().swap(held);
  const size_t available_after = meminfo_bytes("MemAvailable");
  std::printf("8 GiB given back: the host has %.3f -> %.3f GB available; the engine plans against %.3f GB\n",
              available / 1e9, available_after / 1e9, ctx.memory_bytes() / 1e9);
  if (b390) CHECK(available_after > available + (size_t(6) << 30));
  CHECK_EQ(ctx.memory_bytes(), asked);
  CHECK_EQ(l0::Context::gpu_infos()[0].memory_bytes, asked);

  // A limit given (the programs give it before the gate; here, after): the lesser of the figure and of it, the
  // gate's and the plan's; lifted, the figure again.
  l0::Context::set_vram_limit(asked / 2);
  CHECK_EQ(ctx.memory_bytes(), asked / 2);
  CHECK_EQ(l0::Context::gpu_infos()[0].memory_bytes, asked / 2);
  l0::Context::set_vram_limit(0);
  CHECK_EQ(ctx.memory_bytes(), asked);
  // What the process holds (what a limit leaves is the limit less it): 64 MiB of device memory are 64 MiB
  // more while they are held, a moved one is counted once, and freed they are gone.
  const size_t held0 = l0::held_memory();
  size_t held_with = 0;
  {
    l0::Mem mem(ctx, l0::MemKind::Device, size_t(64) << 20);
    l0::Mem moved(std::move(mem));
    held_with = l0::held_memory();
    CHECK_EQ(held_with, held0 + moved.size());
  }
  std::printf("held: %zu MiB, %zu MiB with 64 MiB of device memory, %zu MiB after\n", held0 >> 20, held_with >> 20,
              l0::held_memory() >> 20);
  CHECK_EQ(l0::held_memory(), held0);
  // A physical object of the virtual memory (the KV page pool under several requests) is held too: whole pages, from
  // its making to its destruction.
  {
    l0::ZeVm vm(ctx);
    const size_t bytes = vm.page_size(size_t(64) << 20);
    void* phys = vm.create(bytes);
    CHECK_EQ(l0::held_memory(), held0 + bytes);
    vm.destroy(phys);
  }
  CHECK_EQ(l0::held_memory(), held0);
  std::printf("plannable_memory_test: ok\n");
}
