// Copyright 2023, Roman Gershman.  All rights reserved.
// See LICENSE for licensing terms.
//

#pragma once

#include <absl/base/internal/spinlock.h>
#include <absl/base/optimization.h>
#include <sched.h>

#include <atomic>
#include <cstdint>

#if defined(__x86_64__) || defined(__i386__)
#include <emmintrin.h>
#endif

namespace base {

namespace detail {

inline void CpuPause() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

}  // namespace detail

class ABSL_LOCKABLE SpinLock {
 public:
  SpinLock() = default;
  SpinLock(const SpinLock&) = delete;
  SpinLock& operator=(const SpinLock&) = delete;

  void lock() ABSL_EXCLUSIVE_LOCK_FUNCTION() {
    lock_.Lock();
  }

  void unlock() ABSL_UNLOCK_FUNCTION() {
    lock_.Unlock();
  }

  bool try_lock() ABSL_EXCLUSIVE_TRYLOCK_FUNCTION(true) {
    return lock_.TryLock();
  }

 private:
  absl::base_internal::SpinLock lock_;
};

// Exclusive-only test-and-test-and-set spinlock in 4 bytes. The acquisition is not fair.
//
// A waiter that fails the initial CAS spins on relaxed loads with PAUSE until the lock word reads
// free, and only then retries the CAS. Load-only spinning keeps the cache line shared among the
// waiters, so they do not keep pulling it away from the holder with read-modify-write operations,
// and the holder's unlock store does not queue behind them.
//
// How it differs from the other spinlocks under base/:
// - SpinLock eventually sleeps on a futex. TTASSpinLock never sleeps on a futex.
// - RWSpinLock::lock() registers each contended writer with a fetch_add on the lock word, which is
//   one more RMW on the contended line, and it never yields the CPU. TTASSpinLock has no waiter
//   count and no shared mode.
//
class ABSL_LOCKABLE TTASSpinLock {
 public:
  TTASSpinLock() = default;
  TTASSpinLock(const TTASSpinLock&) = delete;
  TTASSpinLock& operator=(const TTASSpinLock&) = delete;

  void lock() noexcept ABSL_EXCLUSIVE_LOCK_FUNCTION() {
    if (ABSL_PREDICT_FALSE(!try_lock())) {
      LockSlow();
    }
  }

  void unlock() noexcept ABSL_UNLOCK_FUNCTION() {
    word_.store(0, std::memory_order_release);
  }

  bool try_lock() noexcept ABSL_EXCLUSIVE_TRYLOCK_FUNCTION(true) {
    uint32_t expected = 0;
    return word_.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                         std::memory_order_relaxed);
  }

 private:
  void LockSlow() noexcept ABSL_NO_THREAD_SAFETY_ANALYSIS {
    unsigned spins = 0;
    do {
      while (word_.load(std::memory_order_relaxed) != 0) {
        detail::CpuPause();
        if (++spins > 2000) {
          // This is relevant only for oversubscribed setups where the thread holding the lock
          // is preempted and we need to yield to give it a chance to run. Never happens on
          // proper thread-per-core setups but does not hurt to have here.
          sched_yield();
          spins = 0;
        }
      }
    } while (!try_lock());
  }

  std::atomic<uint32_t> word_{0};
};

}  // namespace base
