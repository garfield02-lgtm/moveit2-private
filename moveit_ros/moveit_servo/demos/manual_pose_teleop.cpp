#include <chrono>
#include <thread>
#include <atomic>
#include <mutex>
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <control_msgs/msg/joint_jog.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit_msgs/srv/servo_command_type.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/LinearMath/Quaternion.h>
#ifndef WIN32
#include <termios.h>
#include <unistd.h>
#else
#include <conio.h>
#endif

namespace
{
    // defining servo target node names and setting planning frame names
    const std::string pose_topic_name = "/servo_node/pose_target_cmds";
    const std::string change_service_name = "servo_node/switch_command_type";
    
}