cmake_minimum_required(VERSION 3.20)
project(open_exact_csg LANGUAGES CXX)

get_property(multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT multi_config AND NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(OECSG_OPT_LEVEL "3" CACHE STRING "Optimization level for Release builds")
find_package(Threads REQUIRED)

# The engine has AVX2 code, and portable code for processors and compilers without it.
set(simd_flags "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND NOT CMAKE_CROSSCOMPILING)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native OECSG_HAS_MARCH_NATIVE)
  if(OECSG_HAS_MARCH_NATIVE)
    set(simd_flags -march=native)
  endif()
endif()

add_library(engine OBJECT src/oecsg_engine.cpp)
target_compile_features(engine PRIVATE cxx_std_20)
target_compile_options(engine PRIVATE -Wall -Wextra ${simd_flags}
  $<$<CONFIG:Release>:-O${OECSG_OPT_LEVEL}>)
set_target_properties(engine PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(open_exact_csg SHARED $<TARGET_OBJECTS:engine>)
add_library(open_exact_csg_static STATIC $<TARGET_OBJECTS:engine>)
foreach(library open_exact_csg open_exact_csg_static)
  target_link_libraries(${library} PUBLIC Threads::Threads)
endforeach()

install(TARGETS open_exact_csg open_exact_csg_static)
install(FILES include/open_exact_csg_abi.h TYPE INCLUDE)
