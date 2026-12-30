# CUDA_HOME supplies headers only. Use the NVIDIA driver's libcuda.so.
CXX ?= c++
CXXFLAGS ?= -O3
ifneq ($(CUDA_HOME),)
CPPFLAGS += -I$(CUDA_HOME)/include
endif
LDLIBS += -lcuda

# Keep portable builds by default. Set ARCH_FLAGS=-march=native for a local build.
ARCH_FLAGS ?=
SO_FLAGS = -fvisibility=hidden -fvisibility-inlines-hidden -fno-plt
# Probe the selected compiler, including aliases and compiler wrappers.
SO_FLAGS += $(shell $(CXX) -Werror -fno-semantic-interposition -x c++ -fsyntax-only /dev/null \
            >/dev/null 2>&1 && echo -fno-semantic-interposition)

# Wheel builds write directly into the build tree.
LIB ?= libgemlite_ptx.so
all: $(LIB)

$(LIB): gemlite_ptx.cpp $(wildcard *.h formats/*.h) exports.map
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Wall -Wextra $(SO_FLAGS) $(ARCH_FLAGS) -Wl,--version-script=exports.map -fPIC -shared $< $(LDFLAGS) $(LDLIBS) -o $@

benchmarks: helper/bench_nvfp4 helper/bench_lookup
bench_nvfp4 bench_lookup: %: helper/%

helper/bench_nvfp4 helper/bench_lookup: helper/%: helper/%.cpp gemlite_ptx.h libgemlite_ptx.so
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Wall -Wextra -I. $< $(LDFLAGS) -L. -Wl,-rpath,'$$ORIGIN/..' -lgemlite_ptx $(LDLIBS) -o $@

.PHONY: all benchmarks bench_nvfp4 bench_lookup
