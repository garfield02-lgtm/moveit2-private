/*********************************************************************
 * Software License Agreement (BSD License)
 *
 * Copyright (c) 2023, PickNik LLC
 * All rights reserved.
 *
 * Refactored for Professional Implementation of Pose/Twist/Joint Servo
 *********************************************************************/

#include <chrono>
#include <thread>
#include <atomic>
#include <mutex>

// ROS 2 & Msgs
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <control_msgs/msg/joint_jog.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

// MoveIt
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit_msgs/srv/servo_command_type.hpp>

// TF2 for Quaternion math
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/LinearMath/Quaternion.h>

// Platform specific input
#ifndef WIN32
#include <termios.h>
#include <unistd.h>
#else
#include <conio.h>
#endif

// =================================================================================================
// CONSTANTS & KEY MAPPINGS
// =================================================================================================
namespace
{
// Command Topics
const std::string TWIST_TOPIC = "/servo_node/delta_twist_cmds";
const std::string JOINT_TOPIC = "/servo_node/delta_joint_cmds";
const std::string POSE_TOPIC  = "/servo_node/pose_target_cmds";

// Service for switching Servo modes
const std::string SWITCH_SERVICE = "servo_node/switch_command_type";

// Frames
const std::string PLANNING_FRAME_ID = "base_link";

// Configuration
// *** IMPORTANT: CHANGE "arm" TO MATCH YOUR ROBOT'S SRDF GROUP NAME ***
const std::string PLANNING_GROUP = "arm"; 
const double LINEAR_STEP_M = 0.00005;        // 2 cm per keypress in Pose mode
const double ANGULAR_STEP_RAD = 0.1;      // ~5.7 degrees per keypress in Pose mode
const double TWIST_LINEAR_VEL = 0.5;      // m/s
const double TWIST_ANGULAR_VEL = 1.0;     // rad/s

// Key Codes
constexpr int8_t KEYCODE_RIGHT = 0x43;
constexpr int8_t KEYCODE_LEFT  = 0x44;
constexpr int8_t KEYCODE_UP    = 0x41;
constexpr int8_t KEYCODE_DOWN  = 0x42;
constexpr int8_t KEYCODE_PERIOD    = 0x2E; // .
constexpr int8_t KEYCODE_SEMICOLON = 0x3B; // ;
constexpr int8_t KEYCODE_Q = 0x71;

// Numerical Keys (Joints)
constexpr int8_t KEYCODE_1 = 0x31;
constexpr int8_t KEYCODE_2 = 0x32;
constexpr int8_t KEYCODE_3 = 0x33;
constexpr int8_t KEYCODE_4 = 0x34;
constexpr int8_t KEYCODE_5 = 0x35;
constexpr int8_t KEYCODE_6 = 0x36;
constexpr int8_t KEYCODE_7 = 0x37;

constexpr int8_t KEYCODE_R = 0x72;

// Mode switching
constexpr int8_t KEYCODE_J = 0x6A;
constexpr int8_t KEYCODE_T = 0x74;
constexpr int8_t KEYCODE_P = 0x70;
// Frame switching
constexpr int8_t KEYCODE_W = 0x77;
constexpr int8_t KEYCODE_E = 0x65;
// Angular Axes
constexpr int8_t KEYCODE_A = 0x61; // Roll+
constexpr int8_t KEYCODE_D = 0x64; // Roll-
constexpr int8_t KEYCODE_S = 0x73; // Pitch+
constexpr int8_t KEYCODE_X = 0x78; // Pitch-
constexpr int8_t KEYCODE_Z = 0x7a; // Yaw+
constexpr int8_t KEYCODE_C = 0x63; // Yaw-
} 

// =================================================================================================
// UTILITY: KEYBOARD READER
// =================================================================================================
class KeyboardReader
{
public:
  KeyboardReader() : file_descriptor_(0)
  {
#ifndef WIN32
    tcgetattr(file_descriptor_, &cooked_);
    struct termios raw;
    memcpy(&raw, &cooked_, sizeof(struct termios));
    raw.c_lflag &= ~(ICANON | ECHO);
    raw.c_cc[VEOL] = 1;
    raw.c_cc[VEOF] = 2;
    tcsetattr(file_descriptor_, TCSANOW, &raw);
#endif
  }
  
  void readOne(char* c)
  {
#ifndef WIN32
    int rc = read(file_descriptor_, c, 1);
    if (rc < 0) throw std::runtime_error("read failed");
#else
    *c = static_cast<char>(_getch());
#endif
  } 

  void shutdown() 
  {
#ifndef WIN32
    tcsetattr(file_descriptor_, TCSANOW, &cooked_);
#endif
  }

private:
  int file_descriptor_;
#ifndef WIN32
  struct termios cooked_;
#endif
};

// =================================================================================================
// MAIN CLASS: KEYBOARD SERVO
// =================================================================================================
class KeyboardServo
{
public:
  KeyboardServo();
  int keyLoop();

private:
  // Internal State
  enum class Mode { TWIST, POSE, JOINT };
  Mode current_mode_;
  std::string command_frame_id_;
  double joint_vel_cmd_;
  bool mocap_tracking_enabled_ = false;
  
  bool has_baseline_ = false;
  //constexpr int8_t KEYCODE_M = 0x6d; // 'm' for Mocap Toggle
  // ROS Core
  rclcpp::Node::SharedPtr nh_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr twist_pub_;
  geometry_msgs::msg::Pose initial_mocap_pose_;
  geometry_msgs::msg::Pose initial_robot_pose_;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<control_msgs::msg::JointJog>::SharedPtr joint_pub_;
  rclcpp::Client<moveit_msgs::srv::ServoCommandType>::SharedPtr switch_client_;

  // MoveIt
  std::shared_ptr<moveit::planning_interface::MoveGroupInterface> move_group_;

  // Helpers
  void spinNode();
  void switchMode(Mode new_mode);
  void publishInitialPose();
  
  // Command Processors
  void processTwist(int linear_idx, double val); // 0=x,1=y,2=z,3=roll...
  void processPose(int axis_idx, double val);    // 0=x,1=y,2=z,3=roll...
  void processJoint(int joint_idx, double val);
};

KeyboardServo::KeyboardServo() 
: current_mode_(Mode::TWIST), 
  command_frame_id_(PLANNING_FRAME_ID), 
  joint_vel_cmd_(1.0)
{
  // 1. Initialize Node with Parameter Overrides for MoveIt
  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);
  nh_ = rclcpp::Node::make_shared("servo_keyboard_input", options);

  // 2. Publishers
  twist_pub_ = nh_->create_publisher<geometry_msgs::msg::TwistStamped>(TWIST_TOPIC, 10);
  pose_pub_  = nh_->create_publisher<geometry_msgs::msg::PoseStamped>(POSE_TOPIC, 10);
  joint_pub_ = nh_->create_publisher<control_msgs::msg::JointJog>(JOINT_TOPIC, 10);

  // 3. Service Client
  switch_client_ = nh_->create_client<moveit_msgs::srv::ServoCommandType>(SWITCH_SERVICE);

  // 4. Send Initial Zero Pose to controller (optional but helps startup)
  publishInitialPose();
}

void KeyboardServo::spinNode()
{
  rclcpp::spin(nh_);
}

void KeyboardServo::publishInitialPose()
{
  // The original demo targets the Joint Trajectory Controller directly
  // to move the robot to a "Ready" pose before jogging begins.
  auto traj_pub = nh_->create_publisher<trajectory_msgs::msg::JointTrajectory>(
    "/joint_trajectory_controller/joint_trajectory", 10);
  
  // Wait for the publisher to connect to a subscriber (the controller)
  // This prevents the message from being lost in the "void" on startup.
  rclcpp::Rate wait_rate(1);
  for (size_t i = 0; i < 5 && traj_pub->get_subscription_count() == 0; ++i) {
    RCLCPP_INFO(nh_->get_logger(), "Waiting for joint_trajectory_controller...");
    wait_rate.sleep();
  }

  trajectory_msgs::msg::JointTrajectory traj;
  // Standard Joint Names for many MoveIt demos (panda/ur/kortex)
  // Adjust these strings ONLY if your URDF uses different naming conventions
  traj.joint_names = {"joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"};
  
  trajectory_msgs::msg::JointTrajectoryPoint pt;
  
  // ORIGINAL DEMO VALUES (The "Ready" Pose)
  // These values provide a stable configuration for the arm
  pt.positions = {1.503825306892395, -0.8896090388298035,  -1.4339587688446045, -1.5264092683792114, 0.8403109312057495, 0.06580541282892227}; 
  pt.time_from_start = rclcpp::Duration::from_seconds(2.0);
  
  traj.points.push_back(pt);
  traj.header.stamp = nh_->now();

  RCLCPP_INFO(nh_->get_logger(), "Sending robot to original initial pose...");
  traj_pub->publish(traj);

  // Give the robot time to reach the pose before Servo kicks in
  std::this_thread::sleep_for(std::chrono::milliseconds(2500));
}

void KeyboardServo::switchMode(Mode new_mode)
{
  auto request = std::make_shared<moveit_msgs::srv::ServoCommandType::Request>();
  std::string mode_str;

  switch(new_mode) {
    case Mode::TWIST: 
      request->command_type = moveit_msgs::srv::ServoCommandType::Request::TWIST; 
      mode_str = "TWIST";
      break;
    case Mode::POSE:  
      request->command_type = moveit_msgs::srv::ServoCommandType::Request::POSE; 
      mode_str = "POSE";
      break;
    case Mode::JOINT: 
      request->command_type = moveit_msgs::srv::ServoCommandType::Request::JOINT_JOG; 
      mode_str = "JOINT";
      break;
  }

  // Call Service
  if (switch_client_->wait_for_service(std::chrono::seconds(1))) {
    auto result_future = switch_client_->async_send_request(request);
    // We don't block here to keep key loop responsive, but we log the attempt
    RCLCPP_INFO_STREAM(nh_->get_logger(), "Requesting switch to mode: " << mode_str);
    current_mode_ = new_mode;
  } else {
    RCLCPP_WARN(nh_->get_logger(), "Servo Switch Service not available.");
  }
}

// =================================================================================================
// LOGIC: POSE PROCESSING (The Core Improvement)
// =================================================================================================
void KeyboardServo::processPose(int axis_idx, double dir)
{
  if (!move_group_) {
    RCLCPP_ERROR(nh_->get_logger(), "MoveGroupInterface not initialized!");
    return;
  }

  // 1. Get Current Pose from MoveIt (Replaces TF)
  geometry_msgs::msg::PoseStamped current_ps = move_group_->getCurrentPose();
  geometry_msgs::msg::Pose target_pose = current_ps.pose;
      RCLCPP_INFO(nh_->get_logger(), "current pose | Pos[%.3f %.3f %.3f]", 
    current_ps.pose.position.x, current_ps.pose.position.y, current_ps.pose.position.z);
  // 2. Calculate Step
  if (axis_idx < 3) {
    // Translation (0=x, 1=y, 2=z)
    double step = LINEAR_STEP_M * dir; // e.g. 0.01 * 1.0
    if (axis_idx == 0) target_pose.position.x += step;
    if (axis_idx == 1) target_pose.position.y += step;
    if (axis_idx == 2) target_pose.position.z += step;
  } else {
    // Rotation (3=Roll, 4=Pitch, 5=Yaw)
    double step = ANGULAR_STEP_RAD * dir;

    // Convert current orientation to TF2 Quaternion
    tf2::Quaternion q_current;
    tf2::fromMsg(target_pose.orientation, q_current);

    // Create Delta Quaternion (Relative rotation)
    tf2::Quaternion q_delta;
    double r=0, p=0, y=0;
    if (axis_idx == 3) r = step;
    if (axis_idx == 4) p = step;
    if (axis_idx == 5) y = step;
    q_delta.setRPY(r, p, y);

    // Apply Rotation: q_new = q_current * q_delta (Local frame rotation)
    tf2::Quaternion q_new = q_current * q_delta; 
    q_new.normalize();

    target_pose.orientation = tf2::toMsg(q_new);
  }

  // 3. Publish
  geometry_msgs::msg::PoseStamped msg;
  msg.header.stamp = nh_->now();
  msg.header.frame_id = current_ps.header.frame_id; // Keep consistency
  msg.pose = target_pose;
  pose_pub_->publish(msg);
  
  // Debug output
  RCLCPP_INFO(nh_->get_logger(), "Pose Step | Pos[%.3f %.3f %.3f]", 
    target_pose.position.x, target_pose.position.y, target_pose.position.z);
}

// =================================================================================================
// LOGIC: TWIST PROCESSING
// =================================================================================================
void KeyboardServo::processTwist(int axis_idx, double dir)
{
  auto msg = std::make_unique<geometry_msgs::msg::TwistStamped>();
  msg->header.stamp = nh_->now();
  msg->header.frame_id = command_frame_id_;

  if (axis_idx == 0) msg->twist.linear.x  = TWIST_LINEAR_VEL * dir;
  if (axis_idx == 1) msg->twist.linear.y  = TWIST_LINEAR_VEL * dir;
  if (axis_idx == 2) msg->twist.linear.z  = TWIST_LINEAR_VEL * dir;
  if (axis_idx == 3) msg->twist.angular.x = TWIST_ANGULAR_VEL * dir;
  if (axis_idx == 4) msg->twist.angular.y = TWIST_ANGULAR_VEL * dir;
  if (axis_idx == 5) msg->twist.angular.z = TWIST_ANGULAR_VEL * dir;

  twist_pub_->publish(std::move(msg));
}

// =================================================================================================
// LOGIC: JOINT PROCESSING
// =================================================================================================
void KeyboardServo::processJoint(int joint_idx, double dir)
{
  auto msg = std::make_unique<control_msgs::msg::JointJog>();
  msg->header.stamp = nh_->now();
  msg->header.frame_id = PLANNING_FRAME_ID;
  
  // Note: These names must match your robot description
  msg->joint_names = {"joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"};
  msg->velocities.resize(6, 0.0);
  
  if(joint_idx >= 0 && joint_idx < 6) {
    msg->velocities[joint_idx] = joint_vel_cmd_ * dir;
  }

  joint_pub_->publish(std::move(msg));
}

// =================================================================================================
// MAIN LOOP
// =================================================================================================
int KeyboardServo::keyLoop()
{
  // 1. Start background thread for ROS callbacks (needed for MoveGroup)
  std::thread spin_thread([this]() { this->spinNode(); });
  spin_thread.detach();

  // 2. Initialize MoveGroup (Requires node to be spinning for parameters/callbacks)
  RCLCPP_INFO(nh_->get_logger(), "Initializing MoveGroupInterface...");
  try {
    move_group_ = std::make_shared<moveit::planning_interface::MoveGroupInterface>(nh_, PLANNING_GROUP);
    RCLCPP_INFO(nh_->get_logger(), "MoveGroup Ready. Reference Frame: %s", move_group_->getPlanningFrame().c_str());
  } catch (const std::exception& e) {
    RCLCPP_ERROR(nh_->get_logger(), "Failed to init MoveGroup: %s", e.what());
  }

  KeyboardReader input;
  char c;

  puts("\n\n-------------------------------------------------");
  puts("   SERVO KEYBOARD INPUT (Professional Edition)   ");
  puts("-------------------------------------------------");
  puts(" MODES: (t) Twist | (p) Pose (Step) | (j) Joint  ");
  puts("-------------------------------------------------");
  puts(" TRANSLATION (Twist/Pose Mode):");
  puts("   Up/Down    : +/- X");
  puts("   Left/Right : +/- Y");
  puts("   ; / .      : +/- Z");
  puts("-------------------------------------------------");
  puts(" ROTATION (Twist/Pose Mode):");
  puts("   A / D : +/- Roll (X)");
  puts("   S / X : +/- Pitch (Y)");
  puts("   Z / C : +/- Yaw (Z)");
  puts("-------------------------------------------------");
  puts(" MISC:");
  puts("   1-6 : Joint Jog (in Joint Mode)");
  puts("   W/E : Switch Frame (Base/EEF)");
  puts("   Q   : Quit");
  puts("-------------------------------------------------");

  for(;;) {
    try {
      input.readOne(&c);
    } catch (...) {
      break;
    }

    // -- System Commands --
    if (c == KEYCODE_Q) return 0;

    // Mode Switching
    if (c == KEYCODE_T) { switchMode(Mode::TWIST); continue; }
    if (c == KEYCODE_P) { switchMode(Mode::POSE);  continue; }
    if (c == KEYCODE_J) { switchMode(Mode::JOINT); continue; }

    // Frame Switching
    if (c == KEYCODE_W) { command_frame_id_ = PLANNING_FRAME_ID; RCLCPP_INFO(nh_->get_logger(), "Frame: Base"); continue; }
  //  if (c == KEYCODE_E) { command_frame_id_ = "tool_frame"; RCLCPP_INFO(nh_->get_logger(), "Frame: EEF"); continue; }
  if (c == KEYCODE_E) { command_frame_id_ = "j2s6s200_end_effector"; RCLCPP_INFO(nh_->get_logger(), "Frame: EEF"); continue; }

    // -- Motion Processing --
    
    // Joint Mode Handling
    if (current_mode_ == Mode::JOINT) {
      if (c >= KEYCODE_1 && c <= KEYCODE_6) {
        processJoint(c - KEYCODE_1, 1.0);
      } else if (c == KEYCODE_R) {
        joint_vel_cmd_ *= -1.0;
        RCLCPP_INFO(nh_->get_logger(), "Joint Direction Reversed");
      }
      continue;
    }

    // Cartesian (Twist/Pose) Mapping
    // 0=X, 1=Y, 2=Z, 3=Roll, 4=Pitch, 5=Yaw
    int axis = -1;
    double dir = 0.0;

    switch(c) {
      case KEYCODE_UP:    axis = 0; dir =  1.0; break; // +X
      case KEYCODE_DOWN:  axis = 0; dir = -1.0; break; // -X
      case KEYCODE_LEFT:  axis = 1; dir =  1.0; break; // +Y
      case KEYCODE_RIGHT: axis = 1; dir = -1.0; break; // -Y
      case KEYCODE_SEMICOLON: axis = 2; dir =  1.0; break; // +Z
      case KEYCODE_PERIOD:    axis = 2; dir = -1.0; break; // -Z
      
      case KEYCODE_A: axis = 3; dir =  1.0; break; // +Roll
      case KEYCODE_D: axis = 3; dir = -1.0; break; // -Roll
      case KEYCODE_S: axis = 4; dir =  1.0; break; // +Pitch
      case KEYCODE_X: axis = 4; dir = -1.0; break; // -Pitch
      case KEYCODE_Z: axis = 5; dir =  1.0; break; // +Yaw
      case KEYCODE_C: axis = 5; dir = -1.0; break; // -Yaw
    }

    if (axis != -1) {
      if (current_mode_ == Mode::TWIST) {
        processTwist(axis, dir);
      } else if (current_mode_ == Mode::POSE) {
        processPose(axis, dir);
      }
    }
  }

  return 0;
}

// =================================================================================================
// ENTRY POINT
// =================================================================================================
int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);
  
  KeyboardServo servo;
  servo.keyLoop();

  rclcpp::shutdown();
  return 0;
}