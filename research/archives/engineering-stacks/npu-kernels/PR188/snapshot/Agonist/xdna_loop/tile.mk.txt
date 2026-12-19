CXX ?= c++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Werror -pedantic
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
.PHONY: test-tile clean-tile
test-tile:
	$(CC) $(CFLAGS) -c xdna_loop.c -o .tile-oracle.o
	$(CXX) $(CXXFLAGS) tile64.cc test_tile64.cc .tile-oracle.o -o .tile-test
	./.tile-test
clean-tile:
	rm -f .tile-oracle.o .tile-test
