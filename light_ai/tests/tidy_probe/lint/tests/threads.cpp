// rules_lint.sh self-test: tests may sleep and start threads: no finding.
std::thread th( [] { std::this_thread::sleep_for( ms ); } );
