CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Werror -pedantic
.PHONY: all test clean native-probe
all: test_loop probe
test_loop: xdna_loop.c xdna_loop.h test_loop.c
	$(CC) $(CPPFLAGS) $(CFLAGS) xdna_loop.c test_loop.c -o $@
probe: probe.c
	$(CC) $(CPPFLAGS) $(CFLAGS) probe.c -o $@
native-probe: probe.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -DDG_XDNA_NATIVE probe.c -o probe-native
test: all
	./test_loop
	@rc=0; ./probe /dev/accel/accel0 || rc=$$?; test "$$rc" -eq 77
clean:
	rm -f test_loop probe probe-native
