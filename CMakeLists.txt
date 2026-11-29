# hypercom._core: the shared C++ core (csrc/core, vendored from hypercom-core by its tools/vendor.py) as a nanobind extension module.
# Built by scikit-build-core (pip install .). Flags as R builds the core (-O2, no -march, no fast-math); -ffp-contract=off keeps the
# double-double arithmetic of r_mean exact on compilers that fuse multiply-adds (MSVC does not fuse by default).
cmake_minimum_required(VERSION 3.18...3.31)
project(hypercom LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT MSVC)
  set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")
endif()

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(Threads REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core NB_STATIC STABLE_ABI csrc/module.cpp csrc/score.cpp csrc/screen.cpp csrc/influence.cpp csrc/platform.cpp)
target_include_directories(_core PRIVATE csrc)
target_link_libraries(_core PRIVATE Threads::Threads)
if(MSVC)
  target_compile_options(_core PRIVATE /W3)
else()
  target_compile_options(_core PRIVATE -Wall -ffp-contract=off)
endif()

install(TARGETS _core LIBRARY DESTINATION hypercom)
