#ifndef FDIT_PINNED_RING_HPP
#define FDIT_PINNED_RING_HPP

/*
 * Ferrite-DiT Phase B — Portable Windows WDDM + Linux Async Double-Buffered Block Streamer.
 *
 * Streams non-resident DiT blocks (e.g., FLUX.2 9B or FLUX.3 @ 3072^2 on RTX 3060 8GB WDDM)
 * over PCIe using 2 device staging slots overlapped against compute on a dedicated H2D stream.
 * Zero POSIX dependencies; compiles identically under MSVC, clang-cl, GCC, and Clang.
 */
#include <cuda_runtime.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

namespace fdit {

struct PinnedHostBlock {
    void* ptr = nullptr;
    size_t bytes = 0;

    cudaError_t alloc(size_t n_bytes) {
        free();
        if (n_bytes == 0) return cudaErrorInvalidValue;
        cudaError_t e = cudaHostAlloc(&ptr, n_bytes, cudaHostAllocPortable);
        if (e == cudaSuccess) bytes = n_bytes;
        return e;
    }

    void free() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    PinnedHostBlock() = default;
    ~PinnedHostBlock() { free(); }
    PinnedHostBlock(const PinnedHostBlock&) = delete;
    PinnedHostBlock& operator=(const PinnedHostBlock&) = delete;
};

class DoubleBufBlockStreamer {
public:
    static constexpr int kSlots = 2;

    cudaError_t init(size_t max_block_bytes) {
        destroy();
        /* Guard size_t wrap before 256-byte round-up (#263 P1-3). */
        if (max_block_bytes == 0 || max_block_bytes > (SIZE_MAX - 255u)) {
            return cudaErrorInvalidValue;
        }
        slot_bytes_ = (max_block_bytes + 255u) & ~size_t(255u);
        cudaError_t e = cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking);
        if (e != cudaSuccess) { destroy(); return e; }
        for (int i = 0; i < kSlots; ++i) {
            e = cudaMalloc(&dev_slot_[i], slot_bytes_);
            if (e != cudaSuccess) { destroy(); return e; }
            e = cudaEventCreateWithFlags(&ready_ev_[i], cudaEventDisableTiming);
            if (e != cudaSuccess) { destroy(); return e; }
            e = cudaEventCreateWithFlags(&consumed_ev_[i], cudaEventDisableTiming);
            if (e != cudaSuccess) { destroy(); return e; }
            in_use_[i] = false;
            prefetched_[i] = false;
        }
        return cudaSuccess;
    }

    /* Queue async H2D copy of `host_pinned_src` into ping-pong slot (step_idx & 1). */
    cudaError_t prefetch(int slot, const void* host_pinned_src, size_t n_bytes) {
        if (!h2d_stream_ || slot < 0 || slot >= kSlots ||
            !host_pinned_src || n_bytes == 0 || n_bytes > slot_bytes_) {
            return cudaErrorInvalidValue;
        }
        if (in_use_[slot]) {
            cudaError_t e = cudaStreamWaitEvent(h2d_stream_, consumed_ev_[slot], 0);
            if (e != cudaSuccess) return e;
        }
        cudaError_t e = cudaMemcpyAsync(dev_slot_[slot], host_pinned_src, n_bytes,
                                        cudaMemcpyHostToDevice, h2d_stream_);
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(ready_ev_[slot], h2d_stream_);
        if (e == cudaSuccess) {
            prefetched_[slot] = true;
#ifdef _WIN32
            /* Flush WDDM user-mode command buffer immediately so PCIe H2D overlaps compute. */
            (void)cudaStreamQuery(h2d_stream_);
#endif
        }
        return e;
    }

    /* Make `compute_stream` wait until `slot` finishes H2D and return its device pointer. */
    cudaError_t acquire(int slot, cudaStream_t compute_stream, void** out_dev_ptr) {
        if (!h2d_stream_ || slot < 0 || slot >= kSlots || !out_dev_ptr || !prefetched_[slot]) {
            return cudaErrorInvalidValue;
        }
        cudaError_t e = cudaStreamWaitEvent(compute_stream, ready_ev_[slot], 0);
        if (e != cudaSuccess) return e;
        *out_dev_ptr = dev_slot_[slot];
        return cudaSuccess;
    }

    /* Signal that `compute_stream` has finished reading `slot` so H2D may reuse it. */
    cudaError_t release(int slot, cudaStream_t compute_stream) {
        if (!h2d_stream_ || slot < 0 || slot >= kSlots || !prefetched_[slot]) {
            return cudaErrorInvalidValue;
        }
        in_use_[slot] = true;
        prefetched_[slot] = false;
        cudaError_t e = cudaEventRecord(consumed_ev_[slot], compute_stream);
#ifdef _WIN32
        if (e == cudaSuccess) (void)cudaStreamQuery(compute_stream);
#endif
        return e;
    }

    size_t slot_bytes() const { return slot_bytes_; }

    /* Drain any in-flight H2D copies and clear slot flags (caller must have drained compute_stream). */
    void reset_idle() {
        if (h2d_stream_) {
            (void)cudaStreamSynchronize(h2d_stream_);
        }
        for (int i = 0; i < kSlots; ++i) {
            in_use_[i] = false;
            prefetched_[i] = false;
        }
    }

    void destroy() {
        /* Drain any in-flight H2D DMA before freeing device slots (#263 P1-3). */
        if (h2d_stream_) {
            (void)cudaStreamSynchronize(h2d_stream_);
        }
        for (int i = 0; i < kSlots; ++i) {
            if (ready_ev_[i]) { cudaEventDestroy(ready_ev_[i]); ready_ev_[i] = nullptr; }
            if (consumed_ev_[i]) { cudaEventDestroy(consumed_ev_[i]); consumed_ev_[i] = nullptr; }
            if (dev_slot_[i]) { cudaFree(dev_slot_[i]); dev_slot_[i] = nullptr; }
            in_use_[i] = false;
            prefetched_[i] = false;
        }
        if (h2d_stream_) { cudaStreamDestroy(h2d_stream_); h2d_stream_ = nullptr; }
        slot_bytes_ = 0;
    }

    DoubleBufBlockStreamer() = default;
    ~DoubleBufBlockStreamer() { destroy(); }
    DoubleBufBlockStreamer(const DoubleBufBlockStreamer&) = delete;
    DoubleBufBlockStreamer& operator=(const DoubleBufBlockStreamer&) = delete;

private:
    cudaStream_t h2d_stream_ = nullptr;
    void* dev_slot_[kSlots] = {nullptr, nullptr};
    cudaEvent_t ready_ev_[kSlots] = {nullptr, nullptr};
    cudaEvent_t consumed_ev_[kSlots] = {nullptr, nullptr};
    bool in_use_[kSlots] = {false, false};
    bool prefetched_[kSlots] = {false, false};
    size_t slot_bytes_ = 0;
};

} /* namespace fdit */

#endif /* FDIT_PINNED_RING_HPP */
