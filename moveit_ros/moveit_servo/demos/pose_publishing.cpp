/**
 * Program to print end-effector pose using official MoveIt methods
 * - Uses getCurrentPose() for pose
 * - Uses getCurrentRPY() for Roll-Pitch-Yaw (MoveIt API)
 */

#include <moveit/move_group_interface/move_group_interface.h>
#include <geometry_msgs/msg/pose.hpp>
#include <rclcpp/rclcpp.hpp>

int main(int argc, char* argv[])
{
  rclcpp::init(argc, argv);

  auto node = std::make_shared<rclcpp::Node>(
    "get_eef_pose",
    rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));

  // Executor for current state monitor
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  std::thread spinner([&executor]() { executor.spin(); });

  // MoveIt MoveGroupInterface
  moveit::planning_interface::MoveGroupInterface move_group_interface(node, "arm");

  // End-effector link
  const std::string eef_link = move_group_interface.getEndEffectorLink();
  RCLCPP_INFO(node->get_logger(), "End-effector link: %s", eef_link.c_str());

  // ------------------- Get current pose -------------------
  geometry_msgs::msg::Pose current_pose = move_group_interface.getCurrentPose(eef_link).pose;

  RCLCPP_INFO(
    node->get_logger(),
    "Current pose (quat):\n"
    "  position = [%.6f %.6f %.6f]\n"
    "  quat     = [%.6f %.6f %.6f %.6f]",
    current_pose.position.x,
    current_pose.position.y,
    current_pose.position.z,
    current_pose.orientation.x,
    current_pose.orientation.y,
    current_pose.orientation.z,
    current_pose.orientation.w
  );

  // ------------------- Get RPY via MoveIt API -------------------
  std::vector<double> rpy = move_group_interface.getCurrentRPY(eef_link);
  if (rpy.size() == 3)
  {
    RCLCPP_INFO(
      node->get_logger(),
      "Current RPY (MoveIt API, rad):\n"
      "  roll  = %.6f\n"
      "  pitch = %.6f\n"
      "  yaw   = %.6f",
      rpy[0],
      rpy[1],
      rpy[2]
    );
  }
  else
  {
    RCLCPP_WARN(node->get_logger(), "Failed to get RPY from MoveIt API");
  }

  rclcpp::shutdown();
  spinner.join();
  return 0;
}
