// SPDX-License-Identifier: MIT
// UniqueDir: zero-throw RAII owner of a POSIX DIR* stream (opendir/closedir) for noexcept scan paths.
// Every exit path closes the stream exactly once; closedir() failures are ignored on purpose (the stream is
// read-only, so there is no buffered data to lose).
#pragma once

#include <dirent.h>

#include "core/non_copyable.hpp"

namespace light_ai::platform
{

class UniqueDir : private NonMovable<UniqueDir>
{
public:
    UniqueDir() noexcept = default;
    explicit UniqueDir( DIR* d ) noexcept : dir_( d ) {}
    ~UniqueDir() noexcept { reset(); }

    [[nodiscard]] DIR* get() const noexcept { return dir_; }
    [[nodiscard]] bool valid() const noexcept { return dir_ != nullptr; }

    // Closes the owned stream (if any) and takes ownership of d. Self-reset is a no-op: closing d and then
    // keeping it would leave a dangling DIR*.
    void reset( DIR* d = nullptr ) noexcept
    {
        if ( dir_ == d )
            return;
        if ( dir_ != nullptr )
            static_cast<void>( ::closedir( dir_ ) );
        dir_ = d;
    }

private:
    DIR* dir_ = nullptr;
};

}  // namespace light_ai::platform
