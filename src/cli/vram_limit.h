#pragma once
// The most video memory (VRAM) the engine may hold on a card: b70-serve and b70-decode's --max-vram-gb N, GiB,
// else the environment's B70_MAX_VRAM_GB, else no limit. Both programs apply it (apply_vram_limit) right after the
// flags are read and before anything asks a card, so the hardware gate's figure and every plan's are the limited one.
// Header-only and device-free: tests/cli/vram_limit_test.cc.
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "l0/context.h"

namespace cli {

constexpr uint32_t kMaxVramGbMax = 1024;

// B70_MAX_VRAM_GB's value: a whole number of GiB from 1 to kMaxVramGbMax; empty or absent, no limit (0). Anything else
// throws, naming the variable.
inline size_t vram_limit_from_env(const char* text) {
  if (text == nullptr || *text == '\0') return 0;
  const std::string value(text);
  const std::string range = ": a whole number of GiB, 1.." + std::to_string(kMaxVramGbMax) + ", or unset";
  if (value.find_first_not_of("0123456789") != std::string::npos || value.size() > 4)
    throw std::runtime_error("B70_MAX_VRAM_GB=" + value + range);
  const unsigned long long gb = std::stoull(value);
  if (gb < 1 || gb > kMaxVramGbMax) throw std::runtime_error("B70_MAX_VRAM_GB=" + value + range);
  return size_t(gb) << 30;
}

// The limit in bytes. The flag wins when it is given, 0 included: --max-vram-gb 0 is no limit whatever the variable
// says.
inline size_t vram_limit_bytes(bool flag_given, uint32_t flag_gb, const char* env = std::getenv("B70_MAX_VRAM_GB")) {
  if (flag_given) return size_t(flag_gb) << 30;
  return vram_limit_from_env(env);
}

inline void apply_vram_limit(bool flag_given, uint32_t flag_gb) {
  l0::Context::set_vram_limit(vram_limit_bytes(flag_given, flag_gb));
}

}  // namespace cli
