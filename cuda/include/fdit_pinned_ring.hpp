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

#include <vector>

namespace fdit {

struct PinnedHostBlock {
    void* ptr = nullptr;
    size_t bytes = 0;
    bool owns_ptr = true;

    cudaError_t alloc(size_t n_bytes) {
        free();
        if (n_bytes == 0) return cudaErrorInvalidValue;
        cudaError_t e = cudaHostAlloc(&ptr, n_bytes, cudaHostAllocPortable);
        if (e == cudaSuccess) {
            bytes = n_bytes;
            owns_ptr = true;
        }
        return e;
    }

    /* W-5: Bind to a non-owning 256-byte-aligned slice inside a PinnedHostArena slab. */
    void assign_slice(void* p, size_t n_bytes) {
        free();
        ptr = p;
        bytes = (p != nullptr) ? n_bytes : 0u;
        owns_ptr = false;
    }

    void free() {
        if (ptr) {
            if (owns_ptr) {
                cudaFreeHost(ptr);
            }
            ptr = nullptr;
            bytes = 0;
            owns_ptr = true;
        }
    }

    PinnedHostBlock() = default;
    ~PinnedHostBlock() { free(); }
    PinnedHostBlock(const PinnedHostBlock&) = delete;
    PinnedHostBlock& operator=(const PinnedHostBlock&) = delete;
};

/*
 * W-5: Single-slab contiguous pinned host arena for streamed DiT blocks (FDIT_STREAM_BLOCKS=1/2).
 * Collapses 38-43 separate cudaHostAlloc/cudaFreeHost VidMm round-trips into 1 contiguous
 * cudaHostAllocPortable slab, falling back automatically to chunked/per-block slabs on OOM.
 * Declare BEFORE DoubleBufBlockStreamer on the owning engine so H2D DMA always drains first.
 */
class PinnedHostArena {
public:
    bool reserve_single(size_t total_bytes) {
        if (total_bytes == 0u || total_bytes > (SIZE_MAX - 255u)) return false;
        const size_t aligned_cap = (total_bytes + 255u) & ~size_t(255u);
        void* p = nullptr;
        if (cudaHostAlloc(&p, aligned_cap, cudaHostAllocPortable) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        slabs_.push_back(p);
        cur_base_ = static_cast<uint8_t*>(p);
        cur_used_ = 0u;
        cur_cap_ = aligned_cap;
        return true;
    }

    void* alloc_slice(size_t n_bytes, size_t remaining_hint = 0u) {
        if (n_bytes == 0u || n_bytes > (SIZE_MAX - 255u)) return nullptr;
        const size_t aligned = (n_bytes + 255u) & ~size_t(255u);
        if (cur_base_ && cur_used_ + aligned <= cur_cap_) {
            void* out = cur_base_ + cur_used_;
            cur_used_ += aligned;
            return out;
        }
        static constexpr size_t kFallbackChunkBytes = 512ULL << 20;
        size_t chunk_sz = aligned;
        if (remaining_hint > aligned) {
            const size_t hint_aln = (remaining_hint <= (SIZE_MAX - 255u))
                ? ((remaining_hint + 255u) & ~size_t(255u))
                : aligned;
            const size_t capped = (hint_aln < kFallbackChunkBytes) ? hint_aln : kFallbackChunkBytes;
            if (capped > aligned) chunk_sz = capped;
        }
        void* p = nullptr;
        if (chunk_sz > aligned && cudaHostAlloc(&p, chunk_sz, cudaHostAllocPortable) == cudaSuccess) {
            slabs_.push_back(p);
            cur_base_ = static_cast<uint8_t*>(p);
            cur_used_ = aligned;
            cur_cap_ = chunk_sz;
            return p;
        }
        if (chunk_sz > aligned) (void)cudaGetLastError();
        if (cudaHostAlloc(&p, aligned, cudaHostAllocPortable) == cudaSuccess) {
            slabs_.push_back(p);
            cur_base_ = static_cast<uint8_t*>(p);
            cur_used_ = aligned;
            cur_cap_ = aligned;
            return p;
        }
        (void)cudaGetLastError();
        return nullptr;
    }

    void free_all() {
        for (void* p : slabs_) {
            if (p) (void)cudaFreeHost(p);
        }
        slabs_.clear();
        cur_base_ = nullptr;
        cur_used_ = 0u;
        cur_cap_ = 0u;
    }

    size_t slab_count() const { return slabs_.size(); }

    PinnedHostArena() = default;
    ~PinnedHostArena() { free_all(); }
    PinnedHostArena(const PinnedHostArena&) = delete;
    PinnedHostArena& operator=(const PinnedHostArena&) = delete;

private:
    std::vector<void*> slabs_;
    uint8_t* cur_base_ = nullptr;
    size_t cur_used_ = 0u;
    size_t cur_cap_ = 0u;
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
