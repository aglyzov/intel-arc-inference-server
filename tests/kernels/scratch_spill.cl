// scratch_spill: a kernel whose only job is a small per-thread scratch size, for tests/l0/scratch_reserve_test.cc.
// The same construction as src/kernels/support/scratch_reserve.cl - a volatile array indexed from memory, which the
// compiler keeps in scratch on every die - at 128 bytes a work-item: a hardware thread runs the 16 work-items of the
// sub-group, so its scratch is 16 x 128 = 2,048 bytes, under the 16,384 the reserve sets aside and under what
// linear_prompt_int8 spills.
// Level Zero reports it as a kernel's private memory, not as its spill size.
//
// out is 16 uints, zeroed by the host. Work-item i reads v = out[i] (0), stores v + i + 1 at word
// (v + 17 i) & 31 of its array and writes that word back: out[i] == i + 1.
#define SCRATCH_SPILL_BYTES 128u
#define SCRATCH_SPILL_WORDS (SCRATCH_SPILL_BYTES / 4u)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void scratch_spill(__global uint* restrict out) {
  volatile uint scratch[SCRATCH_SPILL_WORDS];
  const uint i = get_local_id(0);
  const uint v = out[i];
  const uint at = (v + i * 17u) & (SCRATCH_SPILL_WORDS - 1u);
  scratch[at] = v + i + 1u;
  out[i] = scratch[at];
}
