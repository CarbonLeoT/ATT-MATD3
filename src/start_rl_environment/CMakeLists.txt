cmake_minimum_required(VERSION 3.8)
project(start_rl_environment)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)

set(_deps_sysroot "${CMAKE_CURRENT_SOURCE_DIR}/../../.deps/sysroot/usr")
if(EXISTS "${_deps_sysroot}/include/gazebo-11")
  set(GZ_STEPPER_INCLUDE_DIRS
    "${_deps_sysroot}/include"
    "${_deps_sysroot}/include/x86_64-linux-gnu"
    "${_deps_sysroot}/include/gazebo-11"
    "${_deps_sysroot}/include/ignition/math6"
    "${_deps_sysroot}/include/ignition/msgs5"
    "${_deps_sysroot}/include/ignition/transport8"
    "${_deps_sysroot}/include/ignition/common3"
    "${_deps_sysroot}/include/ignition/fuel_tools4"
    "${_deps_sysroot}/include/sdformat-9.7"
    "${_deps_sysroot}/include/eigen3"
  )
  set(GZ_STEPPER_LIBS "")
  foreach(_lib gazebo_client gazebo_transport gazebo_msgs gazebo_common gazebo_util boost_system)
    find_library(_found_${_lib} ${_lib}
      PATHS "${_deps_sysroot}/lib/x86_64-linux-gnu"
      NO_DEFAULT_PATH
      REQUIRED
    )
    list(APPEND GZ_STEPPER_LIBS "${_found_${_lib}}")
  endforeach()
  find_library(_found_protobuf NAMES libprotobuf.so.23 libprotobuf.so protobuf
    PATHS "/lib/x86_64-linux-gnu" "/usr/lib/x86_64-linux-gnu" "${_deps_sysroot}/lib/x86_64-linux-gnu"
    NO_DEFAULT_PATH
    REQUIRED
  )
  list(APPEND GZ_STEPPER_LIBS "${_found_protobuf}" pthread)
else()
  find_package(gazebo REQUIRED)
  set(GZ_STEPPER_INCLUDE_DIRS ${GAZEBO_INCLUDE_DIRS})
  set(GZ_STEPPER_LIBS ${GAZEBO_LIBRARIES})
endif()

add_library(gz_stepper SHARED src/gz_stepper.cpp)
target_include_directories(gz_stepper PRIVATE ${GZ_STEPPER_INCLUDE_DIRS})
target_link_libraries(gz_stepper ${GZ_STEPPER_LIBS})

install(TARGETS gz_stepper
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

install(
  DIRECTORY description launch worlds models
  DESTINATION share/${PROJECT_NAME}
)
ament_package()
