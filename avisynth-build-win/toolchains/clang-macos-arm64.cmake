# ---------------------------------------------------------------------------
#  CMake toolchain: macOS on Apple silicon (arm64), cross-compiled on Windows
#
#  Compiler: the clang of llvm-mingw (any full clang works: it has the Darwin
#  target built in). Linker: lld's Mach-O flavour, as ld64.lld (a copy of
#  llvm-mingw's ld.lld.exe under that name, next to its libc++.dll and
#  libunwind.dll; lld picks the flavour from its file name).
#  System headers and .tbd library stubs: Apple's MacOSX.sdk, not part of any
#  toolchain (Apple's licence): download "Command Line Tools for Xcode" with an
#  Apple ID and extract the SDK (see the cross-compiling for macOS docs).
#
#  Compiles and links only: running needs a Mac (QEMU user mode runs Linux ELF,
#  not Mach-O).
#
#  Usage:
#    cmake -S . -B build-macos -G Ninja ^
#          -DCMAKE_TOOLCHAIN_FILE=.../clang-macos-arm64.cmake ^
#          -DAVS_MACOS_SDK=C:/avsplus_build_deps/MacOSX27.2.sdk
# ---------------------------------------------------------------------------

set(CMAKE_SYSTEM_NAME Darwin)
set(CMAKE_SYSTEM_PROCESSOR arm64)

set(AVS_LLVM_MINGW_ROOT "C:/avsplus_build_deps/llvm-mingw-20261020-ucrt-x86_64" CACHE PATH
    "Root directory of the llvm-mingw installation (its clang is used)")
set(AVS_MACOS_SDK "C:/avsplus_build_deps/MacOSX27.2.sdk" CACHE PATH "The extracted MacOSX.sdk")
set(AVS_MACOS_LD "C:/avsplus_build_deps/macos-ld/ld64.lld.exe" CACHE FILEPATH
    "lld as ld64.lld (Mach-O linker)")

list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES AVS_LLVM_MINGW_ROOT AVS_MACOS_SDK AVS_MACOS_LD)

get_filename_component(_avs_bin "${AVS_LLVM_MINGW_ROOT}/bin" ABSOLUTE)
foreach(_need "${_avs_bin}/clang.exe" "${_avs_bin}/clang++.exe" "${_avs_bin}/llvm-ar.exe"
              "${AVS_MACOS_SDK}/SDKSettings.json" "${AVS_MACOS_LD}")
  if(NOT EXISTS "${_need}")
    message(FATAL_ERROR "macOS cross toolchain: missing '${_need}'")
  endif()
endforeach()

set(CMAKE_C_COMPILER   "${_avs_bin}/clang.exe")
set(CMAKE_CXX_COMPILER "${_avs_bin}/clang++.exe")
set(CMAKE_C_COMPILER_TARGET   arm64-apple-macos11.0)
set(CMAKE_CXX_COMPILER_TARGET arm64-apple-macos11.0)
set(CMAKE_AR     "${_avs_bin}/llvm-ar.exe"     CACHE FILEPATH "")
set(CMAKE_RANLIB "${_avs_bin}/llvm-ranlib.exe" CACHE FILEPATH "")
set(CMAKE_STRIP  "${_avs_bin}/llvm-strip.exe"  CACHE FILEPATH "")

set(CMAKE_OSX_SYSROOT "${AVS_MACOS_SDK}" CACHE PATH "")
set(CMAKE_OSX_DEPLOYMENT_TARGET "11.0" CACHE STRING "")
set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "")

# -fuse-ld=lld: the driver passes the lld style options (-platform_version, -arch); -B: it finds
# ld64.lld in that folder (--ld-path alone would make it assume an old ld64)
get_filename_component(_avs_ld_dir "${AVS_MACOS_LD}" DIRECTORY)
set(CMAKE_EXE_LINKER_FLAGS_INIT    "-fuse-ld=lld -B${_avs_ld_dir}/")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "-fuse-ld=lld -B${_avs_ld_dir}/")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "-fuse-ld=lld -B${_avs_ld_dir}/")

set(CMAKE_FIND_ROOT_PATH "${AVS_MACOS_SDK}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
