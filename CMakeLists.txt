cmake_minimum_required(VERSION 3.25)

set(CMAKE_TOOLCHAIN_FILE
    "${CMAKE_SOURCE_DIR}/vcpkg/scripts/buildsystems/vcpkg.cmake"
    CACHE STRING "vcpkg toolchain file"
)

project(SpectralTransfer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(/W4 /WX /permissive-)

set(Qt6_DIR "C:/Qt/6.11.0/msvc2022_64/lib/cmake/Qt6"
    CACHE PATH "Path to Qt6 cmake files"
)

find_package(FFTW3  CONFIG REQUIRED)
find_package(FFTW3f CONFIG REQUIRED)
find_package(portaudio CONFIG REQUIRED)
find_package(SndFile CONFIG REQUIRED)
find_package(Qt6 COMPONENTS Core Widgets REQUIRED)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

set(SOURCES
    src/main.cpp
    src/audio/AudioBuffer.cpp
    src/audio/StftProcessor.cpp
    src/audio/SpectralTransfer.cpp
    src/gui/MainWindow.cpp
    src/gui/SpectrogramWidget.cpp
)

add_executable(SpectralTransfer ${SOURCES})

target_include_directories(SpectralTransfer PRIVATE
    ${PROJECT_SOURCE_DIR}/src
)

target_link_libraries(SpectralTransfer PRIVATE
    FFTW3::fftw3f
    portaudio
    SndFile::sndfile
    Qt6::Core
    Qt6::Widgets
)