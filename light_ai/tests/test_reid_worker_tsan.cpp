#include <atomic>
#include <chrono>
#include <thread>

#include "check.hpp"
#include "npu/reid_queue.hpp"
#include "suites.hpp"

namespace
{
    // The --reid-log metadata of one job, derived from its timestamp so a result can be checked against it.
    constexpr int kFrameBase = 100;

    bool meta_forwarded( const ReidResult& res ) noexcept
    {
        const int frame = static_cast<int>( res.ts_us / 1000 ) + kFrameBase;
        return res.frame == frame && res.crop_w == frame + 1 && res.crop_h == frame + 2;
    }

    template <class Q>
    int drain_ready( Q& q, int& bad_meta ) noexcept
    {
        int n = 0;
        ReidResult res {};
        while ( q.poll_result( res ) )
        {
            if ( res.ok && res.dim == 4 )
                ++n;
            if ( !meta_forwarded( res ) )
                ++bad_meta;
        }
        return n;
    }
}  // namespace

void test_reid_worker_tsan( TestRun& t )
{
    // (pool_size, infer_core) -> mask: core 2, or core 0 when single-worker (pool < 3) YOLO sits on core 2; never AUTO.
    CHECK( t, reid_cfg::choose_reid_core_mask( 3, 0 ) == 4U );
    CHECK( t, reid_cfg::choose_reid_core_mask( 3, 3 ) == 4U );
    CHECK( t, reid_cfg::choose_reid_core_mask( 3, 4 ) == 4U );
    CHECK( t, reid_cfg::choose_reid_core_mask( 2, 4 ) == 1U );
    CHECK( t, reid_cfg::choose_reid_core_mask( 1, 4 ) == 1U );
    CHECK( t, reid_cfg::choose_reid_core_mask( 0, 4 ) == 1U );
    CHECK( t, reid_cfg::choose_reid_core_mask( 1, 7 ) == 4U );
    CHECK( t, reid_cfg::choose_reid_core_mask( 1, 3 ) == 4U );
    CHECK( t, reid_cfg::choose_reid_core_mask( 1, 0 ) == 4U );

    struct FakeRunner
    {
        std::atomic<int>* processed = nullptr;
        bool operator()( const ReidJob& job, ReidResult& res ) const noexcept
        {
            res.dim = 4;
            res.feat[0] = static_cast<float>( job.local_id );
            res.feat[1] = 1.0f;
            l2_normalize( res.feat.data(), 4 );
            if ( processed )
                processed->fetch_add( 1, std::memory_order_relaxed );
            return true;
        }
    };

    std::atomic<int> processed { 0 };
    int submitted = 0;
    int collected = 0;
    int bad_meta = 0;
    {
        BasicReidQueue<FakeRunner> q( FakeRunner { &processed } );
        for ( int iter = 0; iter < 60; ++iter )
        {
            const int slot = q.try_acquire_slot();
            if ( slot >= 0 )
            {
                const int frame = iter + kFrameBase;
                const ReidJob job { slot, iter % 2, ( iter % 5 ) + 1, static_cast<uint32_t>( iter + 1 ),
                                    static_cast<int64_t>( iter ) * 1000, frame, frame + 1, frame + 2 };
                if ( q.submit( job ) )
                    ++submitted;
            }
            collected += drain_ready( q, bad_meta );
            if ( iter % 7 == 0 )
                std::this_thread::sleep_for( std::chrono::microseconds( 200 ) );
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds( 500 );
        while ( processed.load( std::memory_order_relaxed ) < submitted &&
                std::chrono::steady_clock::now() < deadline )
        {
            const int got = drain_ready( q, bad_meta );
            if ( got > 0 )
                collected += got;
            else
                std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
        }
        collected += drain_ready( q, bad_meta );
    }
    CHECK( t, submitted > 0 );
    CHECK( t, processed.load( std::memory_order_relaxed ) == submitted );
    CHECK( t, collected > 0 && collected <= submitted );
    CHECK( t, bad_meta == 0 );
}
