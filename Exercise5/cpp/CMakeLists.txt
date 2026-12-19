cmake_minimum_required(VERSION 3.16)
project(Exercise5 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use the locally built OpenCV in <repo>/third_party/opencv if present, otherwise any installed one.
list(PREPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/opencv")
find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs highgui ml calib3d features2d dnn)
message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")

set(TASKS
  task1_1_svm_linear
  task1_2_svm_nonlinear
  task1_3_pca
  task1_4_kmeans_points
  task1_4_kmeans_quantization
  task1_5_contour_classifier
  task2_stereo_depth
  task3_1_dnn_classification
  task3_1_dnn_yolo
)
foreach(task ${TASKS})
  add_executable(${task} ${task}.cpp)
  target_link_libraries(${task} PRIVATE ${OpenCV_LIBS})
  target_compile_definitions(${task} PRIVATE
    DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../data"
    MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../models"
    OUTPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/output")
endforeach()
