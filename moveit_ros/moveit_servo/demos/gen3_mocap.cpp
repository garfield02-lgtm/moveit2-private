#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit_msgs/srv/servo_command_type.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>
#include <iomanip>

// --- Global State ---
geometry_msgs::msg::Pose g_last_mocap_pose;
bool g_mocap_received = false;
bool g_mocap_enabled = false;
bool g_baseline_set = false;

geometry_msgs::msg::Pose g_robot_start;
geometry_msgs::msg::Pose g_mocap_start;

int get_key() {
    struct termios oldt, newt;
    int ch;
    tcgetattr(STDIN_FILENO, &oldt);
    newt = oldt;
    newt.c_lflag &= ~(ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &newt);
    int oldf = fcntl(STDIN_FILENO, F_GETFL, 0);
    fcntl(STDIN_FILENO, F_SETFL, oldf | O_NONBLOCK);
    ch = getchar();
    tcsetattr(STDIN_FILENO, TCSANOW, &oldt);
    fcntl(STDIN_FILENO, F_SETFL, oldf);
    return ch;
}

void mocap_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
    g_last_mocap_pose = msg->pose;
    g_mocap_received = true;
}

int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("mocap_rpy_monitor");

    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    std::thread spinner([&executor]() { executor.spin(); });

    auto mocap_sub = node->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/target_pose", 10, mocap_callback);
    auto pose_pub = node->create_publisher<geometry_msgs::msg::PoseStamped>(
        "/servo_node/pose_target_cmds", 10);
    
    auto switch_client = node->create_client<moveit_msgs::srv::ServoCommandType>("servo_node/switch_command_type");

    moveit::planning_interface::MoveGroupInterface move_group(node, "manipulator");
    const std::string eef_link = move_group.getEndEffectorLink();
    const std::string frame_id = "world";

    while (!switch_client->wait_for_service(std::chrono::seconds(1))) {
        if (!rclcpp::ok()) return 0;
        RCLCPP_INFO(node->get_logger(), "Waiting for servo_node...");
    }
    auto request = std::make_shared<moveit_msgs::srv::ServoCommandType::Request>();
    request->command_type = moveit_msgs::srv::ServoCommandType::Request::POSE;
    switch_client->async_send_request(request);

    RCLCPP_INFO(node->get_logger(), "Ready. 'm' to toggle Mocap (Roll/Yaw Switched), 'q' to quit.");
    
    rclcpp::Rate loop_rate(30); 
    while (rclcpp::ok()) {
        int key = get_key();
        if (key == 'q') break;

        if (key == 'm') {
            g_mocap_enabled = !g_mocap_enabled;
            g_baseline_set = false; 
            RCLCPP_INFO(node->get_logger(), "Mocap Tracking: %s", g_mocap_enabled ? "ON" : "OFF");
        } 

        geometry_msgs::msg::Pose current_robot = move_group.getCurrentPose(eef_link).pose;

        if (g_mocap_enabled && g_mocap_received) {
            if (!g_baseline_set) {
                if (std::abs(current_robot.position.x) > 0.0001) {
                    g_robot_start = current_robot;
                    g_mocap_start = g_last_mocap_pose;
                    g_baseline_set = true;
                }
           } else {
                geometry_msgs::msg::PoseStamped cmd;
                cmd.header.stamp = node->now();
                cmd.header.frame_id = frame_id;

                // 1. POSITION MAPPING (Switched logic applied to Translation if desired)
                // If you also want to swap translation X and Z:
                double dx = g_last_mocap_pose.position.x - g_mocap_start.position.x;
                double dy = g_last_mocap_pose.position.y - g_mocap_start.position.y;
                double dz = g_last_mocap_pose.position.z - g_mocap_start.position.z;

                // Standard Leong: X->X, Y->-Z, Z->Y
                // We keep position as is unless you specifically want translation swapped too
                tf2::Vector3 delta_ros(dx, -dz, dy); 
 
                cmd.pose.position.x = g_robot_start.position.x + delta_ros.x();
                cmd.pose.position.y = g_robot_start.position.y + delta_ros.y();
                cmd.pose.position.z = g_robot_start.position.z + delta_ros.z();


                tf2::Quaternion q_m_start, q_m_curr, q_r_start;
                tf2::fromMsg(g_mocap_start.orientation, q_m_start);
                tf2::fromMsg(g_last_mocap_pose.orientation, q_m_curr);
                tf2::fromMsg(g_robot_start.orientation, q_r_start);

                tf2::Quaternion q_delta = q_m_start.inverse() * q_m_curr;

                // SWAPPED MAPPING:
                // Robot Roll (X) <--- Mocap Y (Original Yaw source)
                // Robot Pitch (Y) <--- Mocap -Z
                // Robot Yaw (Z) <--- Mocap X (Original Roll source)
                tf2::Matrix3x3 m_delta(q_delta);
double m_roll, m_pitch, m_yaw;
m_delta.getRPY(m_roll, m_pitch, m_yaw);

// 2. Perform the Swap: 
// Robot Roll  = 
// Robot Pitch = m_pitch
// Robot Yaw   = 
double r_roll  = m_roll; 
double r_pitch = m_pitch;
double r_yaw   = m_yaw;

// 3. Reconstruct the mapped delta quaternion
tf2::Quaternion q_delta_mapped;
q_delta_mapped.setRPY(r_roll, r_pitch, r_yaw);

// 4. Apply to robot start orientation
tf2::Quaternion q_final = q_r_start * q_delta_mapped;
                q_final.normalize();
                cmd.pose.orientation = tf2::toMsg(q_final);
                pose_pub->publish(cmd);

                // Debug print
                tf2::Matrix3x3 m(q_final);
                double r, p, y;
                m.getRPY(r, p, y);
                std::cout << "\rRobot RPY: " 
                          << "R:" << std::fixed << std::setprecision(1) << r * 57.3 << " "
                          << "P:" << p * 57.3 << " "
                          << "Y:" << y * 57.3 << "   " << std::flush;
            }
        }
        loop_rate.sleep();
    }

    rclcpp::shutdown();
    spinner.join();
    return 0;
}