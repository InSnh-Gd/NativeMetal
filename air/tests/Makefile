# SPDX-License-Identifier: BSD-2-Clause-Patent
# Standalone build & ASan/UBSan test harness for NativeMetal backend-neutral AIR frontend (air/).

CXX ?= clang++
LLVM_AS ?= llvm-as
CXXFLAGS ?= -std=gnu++20 -O2 -g -Wall -Wextra -Werror
SAN_FLAGS ?= -fsanitize=address,undefined -fno-omit-frame-pointer

AIR_COMPILER_DIR := ../compiler
include $(AIR_COMPILER_DIR)/sources.mk

LL_FIXTURES := $(wildcard fixtures/*.ll)
BC_FIXTURES := $(patsubst %.ll,%.bc,$(LL_FIXTURES))

.PHONY: all test fuzz fuzz-libfuzzer fixtures clean

all: test fuzz

fixtures/%.bc: fixtures/%.ll
	$(LLVM_AS) $< -o $@

fixtures: $(BC_FIXTURES)

test_air_parser: test_air_parser.cpp $(AIR_FRONTEND_SRCS)
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -I$(AIR_COMPILER_DIR) -o $@ test_air_parser.cpp $(AIR_FRONTEND_SRCS)

test: test_air_parser
	./test_air_parser

fuzz_bitcode_reader_standalone: fuzz_bitcode_reader.cpp $(AIR_COMPILER_DIR)/gm_mtlb_parser.cpp $(BITCODE_SRCS) $(AIR_COMPILER_DIR)/gm_air_metadata.cpp
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -DGM_FUZZ_STANDALONE -I$(AIR_COMPILER_DIR) -o $@ \
		fuzz_bitcode_reader.cpp $(AIR_COMPILER_DIR)/gm_mtlb_parser.cpp $(BITCODE_SRCS) $(AIR_COMPILER_DIR)/gm_air_metadata.cpp

fuzz: fuzz_bitcode_reader_standalone
	./fuzz_bitcode_reader_standalone 25000

fuzz_bitcode_reader_libfuzzer: fuzz_bitcode_reader.cpp $(AIR_COMPILER_DIR)/gm_mtlb_parser.cpp $(BITCODE_SRCS) $(AIR_COMPILER_DIR)/gm_air_metadata.cpp
	$(CXX) $(CXXFLAGS) -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -I$(AIR_COMPILER_DIR) -o $@ \
		fuzz_bitcode_reader.cpp $(AIR_COMPILER_DIR)/gm_mtlb_parser.cpp $(BITCODE_SRCS) $(AIR_COMPILER_DIR)/gm_air_metadata.cpp

fuzz-libfuzzer: fuzz_bitcode_reader_libfuzzer
	./fuzz_bitcode_reader_libfuzzer -runs=25000 -max_len=1024

clean:
	rm -f test_air_parser fuzz_bitcode_reader_standalone fuzz_bitcode_reader_libfuzzer $(BC_FIXTURES)
