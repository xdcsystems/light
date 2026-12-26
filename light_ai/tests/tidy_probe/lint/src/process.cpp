// rules_lint.sh self-test: spawned processes; fork( in a comment, a member and a longer name are no finding.
#include <unistd.h>
void f()
{
    const int pid = ::fork();
    execvp( argv[0], argv );
    std::system( "ls" );
    FILE* p = popen( cmd, "r" );
    ::posix_spawn( &pid, path, nullptr, nullptr, argv, envp );
    sink.open_system( cfg );
    shell.system( cfg );
    const char* text = "fork()";
}
