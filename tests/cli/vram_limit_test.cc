// cli::vram_limit_bytes: the most video memory the engine may hold, from --max-vram-gb N (which wins when given; 0
// is no limit) or from B70_MAX_VRAM_GB (a whole number of GiB, 1..1024; anything else throws, naming the variable),
// or no limit at all.
#include <cstdio>
#include <string>
#include "check.h"
#include "cli/vram_limit.h"

namespace {
template <class Fn>
bool says(Fn&& fn, const std::string& want) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(want) != std::string::npos;
  }
  return false;
}
constexpr size_t gib(size_t n) { return size_t(n) << 30; }
}  // namespace

int main() {
  // Nothing given: no limit
  CHECK_EQ(cli::vram_limit_bytes(false, 0, nullptr), size_t(0));
  CHECK_EQ(cli::vram_limit_bytes(false, 0, ""), size_t(0));
  // The variable
  CHECK_EQ(cli::vram_limit_bytes(false, 0, "1"), gib(1));
  CHECK_EQ(cli::vram_limit_bytes(false, 0, "12"), gib(12));
  CHECK_EQ(cli::vram_limit_bytes(false, 0, "1024"), gib(1024));
  // The flag wins, and 0 on it is no limit whatever the variable says
  CHECK_EQ(cli::vram_limit_bytes(true, 30, "12"), gib(30));
  CHECK_EQ(cli::vram_limit_bytes(true, 0, "12"), size_t(0));
  // What the variable refuses
  CHECK(says([] { (void)cli::vram_limit_bytes(false, 0, "12.5"); }, "B70_MAX_VRAM_GB=12.5: a whole number of GiB"));
  CHECK(says([] { (void)cli::vram_limit_bytes(false, 0, "1025"); }, "B70_MAX_VRAM_GB=1025:"));
  CHECK(says([] { (void)cli::vram_limit_bytes(false, 0, "0"); }, "B70_MAX_VRAM_GB=0:"));
  CHECK(says([] { (void)cli::vram_limit_bytes(false, 0, " 12"); }, "B70_MAX_VRAM_GB= 12:"));
  CHECK(says([] { (void)cli::vram_limit_bytes(false, 0, "4 GiB"); }, "B70_MAX_VRAM_GB=4 GiB:"));
  // Applied as the programs apply it: the limit is the card's until it is lifted (plannable_memory_test reads the
  // figure it gives on a card)
  cli::apply_vram_limit(true, 40);
  CHECK_EQ(l0::Context::vram_limit(), gib(40));
  l0::Context::set_vram_limit(0);
  CHECK_EQ(l0::Context::vram_limit(), size_t(0));
  std::puts("vram_limit_test OK");
  return 0;
}
