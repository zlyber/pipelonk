cmake_minimum_required(VERSION 3.10)

project(ExampleProject VERSION 1.0.0 LANGUAGES CXX ASM)

file(GLOB SOURCES
    ${PROJECT_SOURCE_DIR}/src/*.cpp
    ${PROJECT_SOURCE_DIR}/src/*.S
)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC")

set(CMAKE_ASM_FLAGS "${CMAKE_ASM_FLAGS} -fPIC")

set(LIBRARY_NAME "blst")

add_library(blst STATIC ${SOURCES})

set_target_properties(${LIBRARY_NAME} PROPERTIES VERSION ${PROJECT_VERSION})

install(TARGETS blst
    EXPORT blst_targets
    LIBRARY DESTINATION lib
    INCLUDES DESTINATION include
)

install(FILES ${PROJECT_SOURCE_DIR}/include/blst_t.hpp ${PROJECT_SOURCE_DIR}/include/bytes.h ${PROJECT_SOURCE_DIR}/include/vect.h DESTINATION include/blst)

install(CODE "execute_process(COMMAND ldconfig)")
