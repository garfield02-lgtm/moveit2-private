#include <moveit/move_group_interface/move_group_interface.h>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <iomanip>

// Global storage for Mocap to keep the example simple
geometry_msgs::msg::Pose g_last_mocap_pose;
bool g_mocap_received = false;

void mocap_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
{
  g_last_mocap_pose = msg->pose;
  g_mocap_received = true;
}

int main(int argc, char* argv[])
{
  rclcpp::init(argc, argv);

  auto node = std::make_shared<rclcpp::Node>(
    "mocap_robot_comparator",
    rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));

  // 1. Setup the background spinner (Essential for getCurrentPose to work)
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  std::thread spinner([&executor]() { executor.spin(); });

  // 2. Setup Mocap Subscriber
  auto mocap_sub = node->create_subscription<geometry_msgs::msg::PoseStamped>(
    "/target_pose", 10, mocap_callback);

  // 3. Initialize MoveGroup
  moveit::planning_interface::MoveGroupInterface move_group_interface(node, "arm");
  const std::string eef_link = move_group_interface.getEndEffectorLink();

  RCLCPP_INFO(node->get_logger(), "Starting comparison. End-effector: %s", eef_link.c_str());
  
  rclcpp::Rate loop_rate(10); // 10Hz update
  
  std::cout << std::fixed << std::setprecision(4);

  while (rclcpp::ok()) {
    // Get latest robot pose via MoveIt's background-updated cache
    geometry_msgs::msg::Pose robot_pose = move_group_interface.getCurrentPose(eef_link).pose;
    std::vector<double> robot_rpy = move_group_interface.getCurrentRPY(eef_link);

    if (g_mocap_received) {
      std::cout << "\n------------------------------------------------------------" << std::endl;
      std::cout << "SOURCE |    X    |    Y    |    Z    |  ROLL  | PITCH  |  YAW   |" << std::endl;
      
      // Print Mocap Row (Note: This simple example assumes Mocap is sending RPY 0 for now)
      std::cout << "MOCAP  |" 
                << std::setw(8) << g_last_mocap_pose.position.x << " |"
                << std::setw(8) << g_last_mocap_pose.position.y << " |"
                << std::setw(8) << g_last_mocap_pose.position.z << " |"
                << "  N/A   |  N/A   |  N/A   |" << std::endl;

      // Print Robot Row
      std::cout << "ROBOT  |" 
                << std::setw(8) << robot_pose.position.x << " |"
                << std::setw(8) << robot_pose.position.y << " |"
                << std::setw(8) << robot_pose.position.z << " |";
      
      if (robot_rpy.size() == 3) {
        std::cout << std::setw(7) << robot_rpy[0] << " |"
                  << std::setw(7) << robot_rpy[1] << " |"
                  << std::setw(7) << robot_rpy[2] << " |" << std::endl;
      } else {
        std::cout << "  ERR   |  ERR   |  ERR   |" << std::endl;
      }
    } else {
      RCLCPP_INFO_THROTTLE(node->get_logger(), *node->get_clock(), 2000, "Waiting for Mocap data on /target_pose...");
    }

    loop_rate.sleep();
  }

  rclcpp::shutdown();
  spinner.join();
  return 0;
}