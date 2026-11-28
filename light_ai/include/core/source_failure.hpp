// source_failure.hpp: the disconnect policy behind SourceSupervisor::handle_failure(), SDK-free for the host tests.

#pragma once

#include "core/status.hpp"

enum class SourceFailure : uint8_t
{
    Fatal,       // any error but Errc::Lost: the caller gets it back
    BadChannel,  // Errc::Lost that names no configured channel: fatal too
    Detach       // Errc::Lost on a configured channel: detach it for the prober to re-attach
};

// sources: the number of configured channels, src: the channel the failed frame names.
inline SourceFailure classify_source_failure( Errc code, int src, int sources ) noexcept
{
    if ( code != Errc::Lost )
        return SourceFailure::Fatal;
    if ( src < 0 || src >= sources )
        return SourceFailure::BadChannel;
    return SourceFailure::Detach;
}
