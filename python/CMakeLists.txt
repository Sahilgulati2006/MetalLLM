find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 CONFIG)

if(NOT pybind11_FOUND)
    # Try finding via Python
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    find_package(pybind11 CONFIG REQUIRED PATHS ${pybind11_DIR})
endif()

pybind11_add_module(metal_llm python/bindings.cpp)
target_link_libraries(metal_llm PRIVATE metal_llm_full ${METAL_LIBS})
target_compile_options(metal_llm PRIVATE -fno-objc-arc)