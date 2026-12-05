cmake_minimum_required(VERSION 3.16)
project(green_pellet_counter VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV 4.5 REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio)

add_library(pellet_detector src/detector.cpp)
target_include_directories(pellet_detector PUBLIC include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(pellet_detector PUBLIC ${OpenCV_LIBS})
target_compile_options(pellet_detector PRIVATE -Wall -Wextra -Wpedantic)

add_executable(pellet_counter src/main.cpp)
target_link_libraries(pellet_counter PRIVATE pellet_detector)
target_compile_options(pellet_counter PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
  add_executable(detector_tests tests/detector_tests.cpp)
  target_link_libraries(detector_tests PRIVATE pellet_detector)
  target_compile_options(detector_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME synthetic_detection COMMAND detector_tests)
endif()
