CXX ?= c++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Werror -pedantic
.PHONY: test-dynamic clean-dynamic
DYNAMIC = row256.cc session256.cc session256_cpu.cc dynamic256.cc
test-dynamic:
	$(CXX) $(CXXFLAGS) $(DYNAMIC) test_dynamic256.cc -o .dynamic-test
	./.dynamic-test
clean-dynamic:
	rm -f .dynamic-test
