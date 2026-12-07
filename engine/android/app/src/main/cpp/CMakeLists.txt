cmake_minimum_required(VERSION 3.22.1)
project(vulkan_probe LANGUAGES CXX)
find_program(GLSLANG_VALIDATOR glslangValidator REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(SHADER_SRC ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vector_test.comp)
set(SHADER_SPV ${CMAKE_CURRENT_BINARY_DIR}/vector_test.spv)
set(SHADER_HEADER ${CMAKE_CURRENT_BINARY_DIR}/vector_shader_spv.h)
add_custom_command(OUTPUT ${SHADER_HEADER}
    COMMAND ${GLSLANG_VALIDATOR} -V --target-env vulkan1.0 -o ${SHADER_SPV} ${SHADER_SRC}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/embed_spirv.py ${SHADER_SPV} ${SHADER_HEADER}
    DEPENDS ${SHADER_SRC} ${CMAKE_CURRENT_SOURCE_DIR}/embed_spirv.py
    VERBATIM)
add_custom_target(vector_shader_header DEPENDS ${SHADER_HEADER})
add_library(vulkan_probe SHARED vulkan_probe.cpp ${SHADER_HEADER})
add_dependencies(vulkan_probe vector_shader_header)
target_include_directories(vulkan_probe PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
find_library(vulkan-lib vulkan)
find_library(log-lib log)
target_compile_features(vulkan_probe PRIVATE cxx_std_17)
target_link_libraries(vulkan_probe ${vulkan-lib} ${log-lib})
