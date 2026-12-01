// tidy_probe/src/cpp_record.cpp: rules-pass self-test fixture for custom-no-cpp-record:
// class/struct/union definitions are forbidden in src/**/*.cpp (anonymous namespace or otherwise).
// Near misses below must stay silent.
#include "core/pod_list.hpp"

namespace
{
class AnonClass  // custom-no-cpp-record
{
public:
    int x = 0;
};

struct AnonStruct  // custom-no-cpp-record
{
    int x = 0;
};
}  // namespace

struct GlobalStruct  // custom-no-cpp-record
{
    int x = 0;
};

namespace detail
{
class NamedClass  // custom-no-cpp-record
{
public:
    int x = 0;
};
}  // namespace detail

union RawBits  // custom-no-cpp-record
{
    int i;
    float f;
};

struct Outer  // custom-no-cpp-record
{
    struct Inner;
};

struct Outer::Inner  // custom-no-cpp-record (out-of-line nested definition)
{
    int v = 0;
};

int local_record_use()
{
    struct LocalStruct  // custom-no-cpp-record (local struct inside function)
    {
        int x = 1;
    };
    const LocalStruct s {};
    const AnonClass ac {};
    const AnonStruct as {};
    const GlobalStruct gs {};
    const detail::NamedClass nc {};
    const Outer::Inner in {};
    const RawBits rb { 0 };
    return s.x + ac.x + as.x + gs.x + nc.x + in.v + rb.i;
}

// Near misses: none of the lines below may hit.
struct FwdDecl;

enum class Kind
{
    A,
    B
};

using Count = int;

template struct PodList<int, 4>;

int near_miss_use()
{
    const auto fn = []() { return 1; };
    const Count c = static_cast<Count>( Kind::A );
    PodList<int, 4> list {};
    list.push( fn() + c );
    return list.n;
}
