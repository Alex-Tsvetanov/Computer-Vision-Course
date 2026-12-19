cmake_minimum_required(VERSION 3.16)
project(Exercise3 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use the locally built OpenCV in <repo>/third_party/opencv if present, otherwise any installed one.
# The shape module (task 2.2) comes from opencv_contrib.
list(PREPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/opencv")
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio features2d shape)
message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")

set(TASKS
  task1_1_watershed
  task1_2_inrange
  task1_3_blob_detection
  task1_4_connected_components
  task2_1_template_matching
  task2_2_shape_matching
  task2_3_histogram_comparison
  task3_find_template
)
foreach(task ${TASKS})
  add_executable(${task} ${task}.cpp)
  target_link_libraries(${task} PRIVATE ${OpenCV_LIBS})
  target_compile_definitions(${task} PRIVATE
    DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../data"
    OUTPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/output")
endforeach()
