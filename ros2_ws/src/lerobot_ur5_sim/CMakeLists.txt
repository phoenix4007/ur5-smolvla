cmake_minimum_required(VERSION 3.10)
project(lerobot_ur5_sim)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch worlds config models
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
