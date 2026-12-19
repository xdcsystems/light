// SPDX-License-Identifier: MIT
// externals/biocore/include/biocore/retina_y8.hpp
// Stage 2 retina input shared by CpuNeonFp64Backend and MaliOpenCl3Backend: one deterministic Y8 -> sensory current
// formula, the geometry that both backends validate at init, the sync_file fence wait, and the DMA-BUF identity query.
//
// Formula (identical on both backends, kernel biocore_retina_y8_inject in kernels/biocore_step.cl mirrors it):
//   neuron n (n < active_neurons) owns grid cell (cx, cy) = (n % kRetinaGridX, n / kRetinaGridX) of a
//   kRetinaGridX x ceil(active_neurons / kRetinaGridX) grid laid over the W x H Y8 plane;
//   cell_w = W / kRetinaGridX, cell_h = H / grid_y; the patch is the centred kRetinaPatch x kRetinaPatch block at
//   x0 = cx * cell_w + (cell_w - kRetinaPatch) / 2, y0 = cy * cell_h + (cell_h - kRetinaPatch) / 2;
//   sum = sum of the 16 uint8 samples y8[(y0 + j) * stride + x0 + i] (uint32, <= 4080);
//   retina_na = 0.0f for n in [kBgMotorSliceBegin, kBgMotorSliceEnd) ([208, 256) BG gating slice),
//   else float(sum) * kRetinaGainNa (2^-10 nA per unit: exact in float, max 3.984375 nA).
// The current is ADDED to the neuron's summed sensory current (double on CPU, DD float2 hi/lo on Mali), held
// constant over the k fused ticks of the step, and applied on every step_fused call that passes a frame. It is a pure
// transmembrane current: no ion pool is written, so M_total_ref[4] conservation is untouched.
//
// fd ownership: every fd passed here is BORROWED. Nothing in this module or in the backends closes it.
#pragma once

#include <cstddef>
#include <cstdint>

#include "core/status.hpp"

namespace biocore
{
    constexpr uint32_t kRetinaGridX = 16u;
    constexpr uint32_t kRetinaPatch = 4u;
    constexpr float kRetinaGainNa = 0.0009765625f;  // 2^-10 nA per Y8 unit
    constexpr uint32_t kMaxEintrRetries = 8u;
    constexpr int kRetinaFenceTimeoutMs = 20;

    // Validated once at backend init. enabled == false: step_fused rejects any retina fd.
    struct RetinaGeometry
    {
        bool enabled = false;
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint32_t stride_bytes = 0u;
        uint32_t cell_w = 0u;
        uint32_t cell_h = 0u;
        uint32_t off_x = 0u;
        uint32_t off_y = 0u;
        size_t min_bytes = 0u;
    };

    // Identity of a DMA-BUF: st_dev / st_ino of its anon inode plus its size. A live dma_buf pins its inode, so
    // the pair cannot be reused while a backend still holds an import of the buffer.
    struct DmaBufId
    {
        uint64_t dev = 0u;
        uint64_t ino = 0u;
        uint64_t size = 0u;
    };

    // width == height == stride == 0 -> disabled geometry (ok). Any other combination must give every neuron a
    // kRetinaPatch x kRetinaPatch patch inside its cell, with stride >= width; otherwise Errc::Invalid.
    Status make_retina_geometry( uint32_t width,
                                 uint32_t height,
                                 uint32_t stride_bytes,
                                 uint32_t active_neurons,
                                 RetinaGeometry& out ) noexcept;

    // Waits for a sync_file (or any pollable fd) to become readable. fence_fd < 0 means "already signalled".
    // CLOCK_MONOTONIC deadline, at most kMaxEintrRetries interrupted polls. Fail-closed: Timeout on expiry or
    // retry exhaustion, Invalid on POLLNVAL, Failed on POLLERR / POLLHUP without POLLIN or any other poll error.
    Status wait_sync_fence( int fence_fd, int timeout_ms ) noexcept;

    // fstat + fstatfs(DMA_BUF_MAGIC): Invalid if fd is not a DMA-BUF.
    Status query_dma_buf( int fd, DmaBufId& out ) noexcept;

    // Fstat-only identity (no fstatfs): for cache lookups after query_dma_buf accepted the fd once.
    Status stat_dma_buf( int fd, DmaBufId& out ) noexcept;

    // DMA_BUF_IOCTL_SYNC with bounded EINTR/EAGAIN retries. flags: DMA_BUF_SYNC_{START,END} | DMA_BUF_SYNC_{READ,..}.
    Status dma_buf_cpu_sync( int fd, uint64_t flags ) noexcept;

    // Pure formula: out_na[n] for n < active_neurons. y8 must cover geo.min_bytes.
    void compute_retina_currents( const uint8_t* y8,
                                  const RetinaGeometry& geo,
                                  uint32_t active_neurons,
                                  float* out_na ) noexcept;

    // CPU path: validate the DMA-BUF, mmap it read-only, bracket the read with DMA_BUF_SYNC_START/END | READ,
    // compute the formula into out_na and unmap. The fd stays open (borrowed).
    Status read_retina_currents_mapped( int dma_fd,
                                        const RetinaGeometry& geo,
                                        uint32_t active_neurons,
                                        float* out_na ) noexcept;
}  // namespace biocore
