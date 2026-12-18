CXX ?= c++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Werror -pedantic
.PHONY: test-async clean-async
ASYNC = row256.cc session256_cpu.cc session256.cc dynamic256.cc async256.cc
test-async:
	$(CXX) $(CXXFLAGS) -pthread $(ASYNC) test_async256.cc -o .async-test
	./.async-test
clean-async:
	rm -f .async-test
