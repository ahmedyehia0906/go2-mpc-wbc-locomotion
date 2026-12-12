cmake_minimum_required(VERSION 3.22)
project(go2_mpc_wbc_locomotion CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Eigen3 REQUIRED)
find_package(pinocchio REQUIRED)
find_package(proxsuite REQUIRED)
find_package(OsqpEigen REQUIRED)
find_package(mujoco REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(GTest REQUIRED)
add_compile_definitions(COAL_DISABLE_HPP_FCL_WARNINGS)

enable_testing()

add_library(loco
  src/sim_bridge.cpp
  src/robot_model.cpp
  src/wbc.cpp
  src/logger.cpp
  src/gait.cpp
  src/swing.cpp
  src/foothold.cpp
  src/reference.cpp
  src/srbd_mpc.cpp
  src/controller.cpp
)
target_include_directories(loco PUBLIC include)
target_link_libraries(loco PUBLIC
  Eigen3::Eigen
  pinocchio::pinocchio
  proxsuite::proxsuite
  OsqpEigen::OsqpEigen
  mujoco::mujoco
  yaml-cpp::yaml-cpp
)
target_compile_definitions(loco PUBLIC LOCO_MODEL_DIR="${CMAKE_SOURCE_DIR}/models")

add_executable(sim_main apps/sim_main.cpp)
target_link_libraries(sim_main PRIVATE loco)

add_executable(loco_tests
  tests/test_math.cpp
  tests/test_bridge.cpp
  tests/test_model.cpp
  tests/test_wbc.cpp
  tests/test_gait.cpp
  tests/test_srbd.cpp
)
target_link_libraries(loco_tests PRIVATE loco GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(loco_tests)
