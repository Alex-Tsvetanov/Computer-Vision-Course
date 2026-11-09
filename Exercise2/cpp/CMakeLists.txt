cmake_minimum_required(VERSION 3.16)
project(Exercise2 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use the locally built OpenCV in <repo>/third_party/opencv if present, otherwise any installed one.
list(PREPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/opencv")
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs highgui)
message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")

set(TASKS
  task1_1_erosion_dilation
  task1_2_opening_closing
  task1_3_hit_or_miss
  task1_4_morph_lines
  task2_1_find_contours
  task2_2_bounding_rects_circles
  task2_3_rotated_rects_ellipses
  task2_4_moments
  task3_1_hough_lines
  task3_2_hough_circles
  task4_object_properties
)
foreach(task ${TASKS})
  add_executable(${task} ${task}.cpp)
  target_link_libraries(${task} PRIVATE ${OpenCV_LIBS})
  target_compile_definitions(${task} PRIVATE
    DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../data"
    OUTPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/output")
endforeach()
