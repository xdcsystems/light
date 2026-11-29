// dma_heap: one dma-buf from a Linux dma-heap (DMA_HEAP_IOCTL_ALLOC of the
// kernel's include/uapi/linux/dma-heap.h), shared by RknnEngine (NPU input
// tensors) and AnalyticsStage (the Re-ID aux buffer). Header-only. The caller
// owns the fd, and maps it only if the CPU needs the pixels.

#pragma once

#include <cerrno>
#include <cstddef>
#include <fcntl.h>
#include <linux/dma-heap.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace dma
{
    // A dma-buf fd of bytes from the heap at path, not mapped; -1 with errno set: no heap or no memory.
    inline int alloc_dma_heap_fd( const char* path, size_t bytes ) noexcept
    {
        const int heap = ::open( path, O_RDWR | O_CLOEXEC );
        if ( heap < 0 )
            return -1;
        dma_heap_allocation_data req {};
        req.len = bytes;
        req.fd_flags = O_RDWR | O_CLOEXEC;
        const int rc = ::ioctl( heap, DMA_HEAP_IOCTL_ALLOC, &req );
        const int err = errno;
        ::close( heap );
        errno = err;
        return rc < 0 ? -1 : static_cast<int>( req.fd );
    }
}  // namespace dma
