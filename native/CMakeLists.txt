cmake_minimum_required(VERSION 3.15)
project(tensorforge_native_lookup LANGUAGES CXX)

add_library(tensorforge_native_lookup SHARED codebook_lookup.cpp int4_linear.cpp)
target_compile_features(tensorforge_native_lookup PRIVATE cxx_std_17)
set_target_properties(tensorforge_native_lookup PROPERTIES
    CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
if(MSVC)
    target_compile_options(tensorforge_native_lookup PRIVATE /W4 /fp:precise $<$<CONFIG:Release>:/O2>)
else()
    target_compile_options(tensorforge_native_lookup PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
endif()
