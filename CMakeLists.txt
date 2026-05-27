cmake_minimum_required(VERSION 3.18)
project(zed_open_capture_py LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Where scikit-build-core wants the wheel's binary contents to land.
if(NOT DEFINED SKBUILD_PROJECT_NAME)
    set(SKBUILD_PROJECT_NAME zed_open_capture)
endif()

# ---- zed-open-capture (vendored as submodule, built static-ish) ----------
# We disable the examples (avoids OpenCV-system dep) and let the upstream
# CMakeLists build libzed_open_capture as a shared library, which we then
# bundle into the wheel alongside the python extension.
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_VIDEO    ON  CACHE BOOL "" FORCE)
set(BUILD_SENSORS  ON  CACHE BOOL "" FORCE)
# Upstream's CMake uses pre-3.5 policies in places; allow.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
add_subdirectory(third_party/zed-open-capture EXCLUDE_FROM_ALL)

# ---- pybind11 -----------------------------------------------------------
add_subdirectory(third_party/pybind11)

# ---- Native extension ---------------------------------------------------
pybind11_add_module(_native cpp/bindings.cpp)

target_include_directories(_native PRIVATE
    third_party/zed-open-capture/include
    /usr/include/hidapi   # for hidapi.h, transitively included
)
target_compile_definitions(_native PRIVATE
    SENSORS_MOD_AVAILABLE
    VIDEO_MOD_AVAILABLE
)
target_link_libraries(_native PRIVATE zed_open_capture)

# Make the extension look next to it for libzed_open_capture.so
set_target_properties(_native PROPERTIES
    INSTALL_RPATH "$ORIGIN"
    BUILD_WITH_INSTALL_RPATH ON
)

# ---- Install (into the wheel) -------------------------------------------
# Destinations are relative to pyproject.toml's [tool.scikit-build] wheel.install-dir.
install(TARGETS _native LIBRARY DESTINATION .)
install(TARGETS zed_open_capture LIBRARY DESTINATION .)
