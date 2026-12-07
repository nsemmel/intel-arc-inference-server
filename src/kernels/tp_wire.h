// tp_wire.h - tp.cl's crossing protocol as shared pieces (included by tp.cl's TP_CROSS family, by
// qwen4exp/q4_moe.cl's wired MoE, MOE_TP_WIRE, and by gemv.cl's GEMV_TP_SEND): the landing buffer's layout, the
// system-scope load, the wait's failure record and the per-chunk call numbers. tp.cl's header comment states the
// protocol; runtime/tp_protocol.h mirrors it on the host. The includer defines M, TP_MROWS, DATA_WORDS (the slot's
// data words) and J_CHUNKS (FOLD_G x TP_MROWS).
#define TP_SLOTS 2u
#define TP_FLAG_STRIDE 16u
#define TP_PAGE 1024u
#ifndef TP_TRAILER_STRIDE
#define TP_TRAILER_STRIDE 16u
#endif

#define SYS_LOAD(p, order) \
  atomic_load_explicit((volatile __global atomic_uint*)(p), order, memory_scope_all_svm_devices)

// LAND_LOAD: a load of a landing word the other card wrote (flag, stamp, data). On the peer route the landing is
// in this card's VRAM and LAND_LOAD is SYS_LOAD. TP_LAND_HOST=1 builds the host route's _LH binaries, whose
// landing is pinned host memory. The Xe2 L3 caches host memory and is snooped only on a miss, and an atomic load
// is an L3 atomic_or, so once a polled line is in L3 the writer's later stores never show. The _LH binaries read
// every landing word with an LSC load with side effects, L1 and L3 uncached (IGC's builtin, declared by hand as
// bw_sum.cl declares its LSC loads), which reads host memory each time. `order` is dropped there: every reader's
// barrier and acquire fence after its wait keep the data loads behind the flag.
#ifndef TP_LAND_HOST
#define TP_LAND_HOST 0
#endif
#if TP_LAND_HOST
enum LSC_LDCC {
  LSC_LDCC_DEFAULT = 0, LSC_LDCC_L1UC_L3UC = 1, LSC_LDCC_L1UC_L3C = 2,
  LSC_LDCC_L1C_L3UC = 3, LSC_LDCC_L1C_L3C = 4, LSC_LDCC_L1S_L3UC = 5,
  LSC_LDCC_L1S_L3C = 6, LSC_LDCC_L1IAR_L3C = 7
};
uint __builtin_IB_lsc_load_se_global_uint(const __global uint* base, int immElemOff, enum LSC_LDCC cacheOpt);
#define LAND_LOAD(p, order) \
  __builtin_IB_lsc_load_se_global_uint((const __global uint*)(p), 0, LSC_LDCC_L1UC_L3UC)
#else
#define LAND_LOAD(p, order) SYS_LOAD(p, order)
#endif

#define TRAILER(slot, j) (TP_SLOTS * DATA_WORDS + ((slot) * J_CHUNKS + (j)) * TP_TRAILER_STRIDE)
#define FLAG_BASE (((TP_SLOTS * DATA_WORDS + TP_SLOTS * J_CHUNKS * TP_TRAILER_STRIDE) + TP_PAGE - 1) / TP_PAGE * TP_PAGE)
#define FLAG(slot, j) (FLAG_BASE + ((slot) * J_CHUNKS + (j)) * TP_FLAG_STRIDE)

inline void tp_record(__global uint* state, uint status, uint got, uint stamp, uint want, uint j) {
  atomic_inc((volatile __global uint*)(state + 5));
  if (atomic_cmpxchg((volatile __global uint*)state, 0u, status) == 0u) {
    state[1] = got;
    state[2] = stamp;
    state[3] = want;
    state[4] = j;
  }
}

// After a stale trailer (tp_stamp's re-reads exhausted): the loads until it reads `want` after all, ~0u if never
// within the bound (a lost one), in state[6] for the first stale chunk.
inline void tp_late(__global uint* state, __global const uint* trailer, uint want, uint spin_limit) {
  uint i = 0u;
  while (LAND_LOAD(trailer, memory_order_acquire) != want && ++i < spin_limit) {
  }
  atomic_cmpxchg((volatile __global uint*)(state + 6), 0u, i < spin_limit ? i + 1u : ~0u);
}

// The chunk's stamp once its flag reads the call: a stale stamp is read again, up to `spin_limit` loads, before the wait
// fails - the reader can see the flag before the stamp line it follows (two-card stress, qwen4exp_tp_wire_test
// --stress: 1 list in ~55,000, at row 1, the stamp right on the next load; served tp MTP failed a request so). state[7]
// counts the stamps read late this way. Returns the last stamp read.
inline uint tp_stamp(__global uint* state, __global const uint* trailer, uint want, uint spin_limit) {
  uint stamp = LAND_LOAD(trailer, memory_order_acquire);
  if (stamp == want) return stamp;
  for (uint i = 0u; stamp != want && i < spin_limit; ++i)
    stamp = LAND_LOAD(trailer, memory_order_acquire);
  if (stamp == want) atomic_inc((volatile __global uint*)(state + 7));
  return stamp;
}

// This chunk's next call number, and the counters of the rows this list does not run kept level with it.
inline uint tp_next(__global uint* ctr, uint g, uint m) {
  const uint j = g * TP_MROWS + m;
  const uint n = ctr[j] + 1u;
  ctr[j] = n;
  if (m == 0u)
    for (uint r = M; r < TP_MROWS; ++r) ctr[g * TP_MROWS + r] = n;
  return n;
}
