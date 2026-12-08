#pragma once
// CPU <-> PCIe-device ordering for memory a card reads or writes by DMA (host USM, and the BAR-mapped VRAM that
// Level Zero events live in on Xe2): the Linux kernel's dma_wmb() / dma_rmb().
//
// A card observes in the outer-shareable domain. On AArch64 a C++ fence is `dmb ish` / `dmb ishld`, which only orders
// the inner-shareable domain, and NEO adds no barrier of its own: zeEventHostSignal is a plain store into the event,
// and its host waits end in a volatile load in a poll loop, whose exit branch does not order the loads after it (a
// control dependency orders load -> store, not load -> load). x86 is TSO and needs only a compiler barrier.
//
// dma_wmb() orders stores to host memory before a store the card acts on, as Linux's writel() does (`dmb oshst`).
#include <atomic>

namespace l0 {
// Order every earlier CPU store to host memory before a later store the card acts on (an event signal).
inline void dma_wmb() {
#if defined(__aarch64__)
  __asm__ __volatile__("dmb oshst" ::: "memory");
#elif defined(__x86_64__)
  std::atomic_signal_fence(std::memory_order_seq_cst);
#else
#error "dma_wmb: no barrier for this architecture"
#endif
}
// Order the CPU's read that saw a completion before its later reads of what the card wrote.
inline void dma_rmb() {
#if defined(__aarch64__)
  __asm__ __volatile__("dmb oshld" ::: "memory");
#elif defined(__x86_64__)
  std::atomic_signal_fence(std::memory_order_seq_cst);
#else
#error "dma_rmb: no barrier for this architecture"
#endif
}
}  // namespace l0
