CXX ?= c++
CC ?= cc
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Werror -pedantic
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
.PHONY: test-session clean-session
SESSION = row256.cc session256.cc session256_cpu.cc
test-session:
	$(CC) $(CFLAGS) -c xdna_loop.c -o .session-oracle.o
	$(CXX) $(CXXFLAGS) $(SESSION) test_session256.cc .session-oracle.o -o .session-test
	./.session-test
clean-session:
	rm -f .session-oracle.o .session-test
