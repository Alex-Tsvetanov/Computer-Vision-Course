cmake_minimum_required(VERSION 3.16)
project(Exercise4 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Use the locally built OpenCV in <repo>/third_party/opencv if present, otherwise any installed one.
list(PREPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/opencv")
find_package(OpenCV 4 REQUIRED COMPONENTS
  core imgproc imgcodecs highgui videoio features2d flann calib3d objdetect stitching)
message(STATUS "OpenCV ${OpenCV_VERSION} from ${OpenCV_DIR}")

set(TASKS
  task1_1a_harris
  task1_1b_shi_tomasi
  task1_2a_feature_detection
  task1_2b_feature_description
  task1_2c_flann_matching
  task1_2d_akaze_matching
  task1_2e_akaze_tracking
  task1_2f_feature_homography
  task1_3_stitching
  task2_1_face_eye_detection
  task2_2_face_anonymize
)
foreach(task ${TASKS})
  add_executable(${task} ${task}.cpp)
  target_link_libraries(${task} PRIVATE ${OpenCV_LIBS})
  target_compile_definitions(${task} PRIVATE
    DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../data"
    OUTPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/output")
endforeach()
