// tidy_probe/tests/harness.cpp: rules-pass self-test fixture (#93): a file directly in a tests/ directory is the
// test harness, which prints with std::cout and printf, so custom-no-printf and custom-no-std-stream stay silent;
// custom-no-cpp-record is also exempt under tests/*.cpp (fakes/tables). The other rules still hold there (one
// function-local static: one hit in expected_rules.txt).
#include <cstdio>
#include <iostream>

struct HarnessFixture
{
    int x = 0;
};

int harness_count()
{
    static int calls = 0;  // custom-no-static-local
    const HarnessFixture fix {};
    std::printf( "calls %d\n", ++calls );
    std::cout << calls << ' ' << fix.x << '\n';
    return calls;
}
