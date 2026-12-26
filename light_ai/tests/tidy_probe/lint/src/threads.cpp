// rules_lint.sh self-test: polling sleeps and bare threads; std::thread and sleep_for( in a comment are no finding.
#include <thread>
void f()
{
    std::this_thread::sleep_for( std::chrono::milliseconds( 1 ) );
    std::this_thread::yield();
    ::nanosleep( &ts, nullptr );
    ::sleep( 1 );
    std::thread worker;
    ::pthread_create( &th, nullptr, body, nullptr );
    const std::thread::id self = std::this_thread::get_id();
    const char* text = "usleep( 5 )";
    self_sleep( 1 );
    cpu.sleep( 1 );
    std::this_thread::sleep_until( grid );  // the allowlist names it
}
