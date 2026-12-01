#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit_msgs/srv/servo_command_type.hpp>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>

#include <rclcpp/rclcpp.hpp>

#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>

#include <Eigen/Dense>

// Use the exact filter implementation from filter_eval_core.hpp.
#include "moveit_servo/filter_eval.hpp"

#include <termios.h>
#include <unistd.h>
#include <fcntl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <thread>

using namespace Eigen;

// ============================================================================
// Servo control mode
// ============================================================================

enum class ControlMode {
    POSE,
    TWIST
};

static const char* modeName(ControlMode m)
{
    return m == ControlMode::POSE ? "POSE" : "TWIST";
}

static int modeToServoType(ControlMode m)
{
    using R = moveit_msgs::srv::ServoCommandType::Request;
    return m == ControlMode::POSE ? R::POSE : R::TWIST;
}

// ============================================================================
// Filter wrapper
//
// This class intentionally does NOT reimplement the IAEKF-VB equations.
// It uses the implementation in filter_eval_core.hpp directly so that
// filtered_pose_tracking and filter_eval_core use the same filter.
// ============================================================================

class filter
{
public:

    filter()
        : impl_(makeFilterParams())
    {
    }

    void initialise(const Vector3d& position,
                    const Quaterniond& orientation)
    {
        Quaterniond q = orientation;

        if (q.norm() < 1e-12) {
            q = Quaterniond::Identity();
        } else {
            q.normalize();
        }

        impl_.initialise(position, q);
    }

    void covariance_prediction(double dt)
    {
        impl_.predict(dt);
    }

    void meas_update(const fe::VecZ& measurement)
    {
        impl_.update(measurement);
    }

    Vector3d getPosition() const
    {
        return impl_.position();
    }

    Quaterniond getOrientation() const
    {
        return impl_.orientation();
    }

    Vector3d getAngularVelocity() const
    {
        return impl_.angularVelocity();
    }

    Vector3d getLinearVelocity() const
    {
        return impl_.linearVelocity();
    }

private:

    static fe::FilterParams makeFilterParams()
    {
        fe::FilterParams fp;

        // --------------------------------------------------------------------
        // These are the same defaults used by filter_eval_core.hpp.
        // --------------------------------------------------------------------

        // Process noise
        fp.q_pos    = 1e-7;
        fp.q_quat   = 1e-7;
        fp.q_vel    = 1e-4;
        fp.q_angvel = 1e-4;

        // Initial covariance
        fp.p0_pos    = 1e-4;
        fp.p0_quat   = 1e-4;
        fp.p0_vel    = 1e-4;
        fp.p0_angvel = 1e-4;

        // Standard KF values
        fp.r_pos  = 1e-6;
        fp.r_quat = 1e-6;

        // IAEKF-VB
        fp.vb_r0_pos  = 1e-6;
        fp.vb_r0_quat = 1e-6;

        fp.vb_forget = 0.9996;
        fp.vb_tau    = 6.0;

        fp.vb_dof_a = 1.0;
        fp.vb_dof_b = 5.0;

        fp.vb_max_iter = 5;
        fp.vb_tol      = 1e-6;

        return fp;
    }

    fe::IAEKFVB impl_;
};


// ============================================================================
// Global state
// ============================================================================

filter robot_filter;

bool filter_init = false;
bool mocap_rec = false;
bool is_baseline_set = false;
bool mocap_set = false;

double max_vel = 0.25;
double max_ang = 0.8;

geometry_msgs::msg::Pose start_rob;
geometry_msgs::msg::Pose start_mocap;

rclcpp::Time last_f_time;

std::mutex f_mutex;


// ============================================================================
// Filter output state
// ============================================================================

struct State
{
    geometry_msgs::msg::Pose pose;

    Vector3d lin_vel = Vector3d::Zero();
    Vector3d ang_vel = Vector3d::Zero();
};

State filter_state;


// ============================================================================
// Non-blocking keyboard input
// ============================================================================

int get_key()
{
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


// ============================================================================
// Utility
// ============================================================================

static double clamp(double velocity, double max_velocity)
{
    return std::max(
        -max_velocity,
        std::min(max_velocity, velocity)
    );
}


// ============================================================================
// Apply angular velocity to a quaternion
// ============================================================================

tf2::Quaternion applyAngularVelocity(
    const tf2::Quaternion& q,
    const Vector3d& omega,
    double time)
{
    const double angle = omega.norm() * time;

    if (angle < 1e-9)
        return q;

    const Vector3d axis = omega / omega.norm();

    tf2::Quaternion dq;

    dq.setRotation(
        tf2::Vector3(axis.x(), axis.y(), axis.z()),
        angle
    );

    return (q * dq).normalized();
}


// ============================================================================
// Quaternion error
// ============================================================================

Vector3d quaternionError(
    const tf2::Quaternion& qd,
    const tf2::Quaternion& qc)
{
    tf2::Quaternion qe = qc.inverse() * qd;

    if (qe.w() < 0.0) {
        qe = tf2::Quaternion(
            -qe.x(),
            -qe.y(),
            -qe.z(),
            -qe.w()
        );
    }

    const double w = std::clamp(
        static_cast<double>(qe.w()),
        -1.0,
        1.0
    );

    const double angle = 2.0 * std::acos(w);

    const double s =
        std::sqrt(
            std::max(
                0.0,
                1.0 - w * w
            )
        );

    if (s < 1e-6)
        return Vector3d::Zero();

    return Vector3d(
        qe.x() / s,
        qe.y() / s,
        qe.z() / s
    ) * angle;
}


// ============================================================================
// Servo mode switching
// ============================================================================

void setServoMode(
    rclcpp::Client<moveit_msgs::srv::ServoCommandType>::SharedPtr client,
    ControlMode mode,
    rclcpp::Logger logger)
{
    auto req =
        std::make_shared<
            moveit_msgs::srv::ServoCommandType::Request>();

    req->command_type = modeToServoType(mode);

    client->async_send_request(
        req,
        [mode, logger](
            rclcpp::Client<
                moveit_msgs::srv::ServoCommandType
            >::SharedFuture)
        {
            RCLCPP_INFO(
                logger,
                "Servo set to %s mode",
                modeName(mode)
            );
        }
    );
}


// ============================================================================
// Motion-capture callback
//
// The important change here is that the callback now feeds the exact same
// fe::IAEKFVB implementation used by filter_eval_core.hpp.
//
// Measurement:
//
//   z = [ px py pz qw qx qy qz ]^T
//
// The filter handles:
//   - quaternion normalization
//   - quaternion hemisphere/sign consistency
//   - prediction
//   - iterated update
//   - adaptive VB covariance
//   - covariance symmetry
// ============================================================================

void mocap_cb(
    const geometry_msgs::msg::PoseStamped::SharedPtr msg)
{
    std::lock_guard<std::mutex> lock(f_mutex);

    // ------------------------------------------------------------------------
    // Convert incoming pose to Eigen
    // ------------------------------------------------------------------------

    Vector3d position(
        msg->pose.position.x,
        msg->pose.position.y,
        msg->pose.position.z
    );

    Quaterniond orientation(
        msg->pose.orientation.w,
        msg->pose.orientation.x,
        msg->pose.orientation.y,
        msg->pose.orientation.z
    );

    // Protect against a malformed mocap quaternion.
    if (orientation.norm() < 1e-12)
        return;

    orientation.normalize();


    // ------------------------------------------------------------------------
    // First measurement initializes the filter.
    // ------------------------------------------------------------------------

    if (!filter_init)
    {
        robot_filter.initialise(
            position,
            orientation
        );

        last_f_time = msg->header.stamp;

        filter_init = true;

        return;
    }


    // ------------------------------------------------------------------------
    // Calculate sample time
    // ------------------------------------------------------------------------

    const double dt =
        (rclcpp::Time(msg->header.stamp) - last_f_time).seconds();

    if (!std::isfinite(dt) || dt <= 0.0)
        return;


    // ------------------------------------------------------------------------
    // Prediction
    //
    // This now uses the prediction model from filter_eval_core.hpp:
    //
    //   p(k+1) = p(k) + v(k) dt
    //
    //   q(k+1) = q(k) * dq(w dt)
    //
    // followed by the filter's covariance prediction.
    // ------------------------------------------------------------------------

    robot_filter.covariance_prediction(dt);


    // ------------------------------------------------------------------------
    // Measurement vector
    //
    // z = [ position | quaternion ]
    // ------------------------------------------------------------------------

    fe::VecZ z;

    z <<
        position.x(),
        position.y(),
        position.z(),
        orientation.w(),
        orientation.x(),
        orientation.y(),
        orientation.z();


    // ------------------------------------------------------------------------
    // IAEKF-VB measurement update
    // ------------------------------------------------------------------------

    robot_filter.meas_update(z);


    // ------------------------------------------------------------------------
    // Read filtered state
    // ------------------------------------------------------------------------

    const Vector3d filtered_position =
        robot_filter.getPosition();

    Quaterniond filtered_orientation =
        robot_filter.getOrientation();

    Vector3d filtered_linear_velocity =
        robot_filter.getLinearVelocity();

    Vector3d filtered_angular_velocity =
        robot_filter.getAngularVelocity();


    // Final defensive quaternion normalization.
    if (filtered_orientation.norm() > 1e-12)
        filtered_orientation.normalize();
    else
        filtered_orientation = Quaterniond::Identity();


    // ------------------------------------------------------------------------
    // Populate shared filter state
    // ------------------------------------------------------------------------

    filter_state.pose.position.x =
        filtered_position.x();

    filter_state.pose.position.y =
        filtered_position.y();

    filter_state.pose.position.z =
        filtered_position.z();

    filter_state.pose.orientation.w =
        filtered_orientation.w();

    filter_state.pose.orientation.x =
        filtered_orientation.x();

    filter_state.pose.orientation.y =
        filtered_orientation.y();

    filter_state.pose.orientation.z =
        filtered_orientation.z();

    filter_state.lin_vel =
        filtered_linear_velocity;

    filter_state.ang_vel =
        filtered_angular_velocity;


    // ------------------------------------------------------------------------
    // Update callback timing
    // ------------------------------------------------------------------------

    last_f_time = msg->header.stamp;

    mocap_rec = true;
}


// ============================================================================
// Main
// ============================================================================

int main(
    int argc,
    char* argv[])
{
    rclcpp::init(argc, argv);

    auto node =
        std::make_shared<rclcpp::Node>(
            "mocap_vbaiekf_servo"
        );


    // ------------------------------------------------------------------------
    // Executor
    // ------------------------------------------------------------------------

    rclcpp::executors::MultiThreadedExecutor executor(
        rclcpp::ExecutorOptions(),
        2
    );

    executor.add_node(node);

    std::thread spinner(
        [&executor]()
        {
            executor.spin();
        }
    );


    // ------------------------------------------------------------------------
    // Subscribers / publishers
    // ------------------------------------------------------------------------

    auto mocap_sub =
        node->create_subscription<
            geometry_msgs::msg::PoseStamped>(
            "/target_pose",
            10,
            mocap_cb
        );


    auto pose_pub =
        node->create_publisher<
            geometry_msgs::msg::PoseStamped>(
            "/servo_node/pose_target_cmds",
            10
        );


    auto twist_pub =
        node->create_publisher<
            geometry_msgs::msg::TwistStamped>(
            "/servo_node/delta_twist_cmds",
            10
        );


    // ------------------------------------------------------------------------
    // Servo switching
    // ------------------------------------------------------------------------

    auto switch_client =
        node->create_client<
            moveit_msgs::srv::ServoCommandType>(
            "servo_node/switch_command_type"
        );


    // ------------------------------------------------------------------------
    // MoveIt
    // ------------------------------------------------------------------------

    moveit::planning_interface::MoveGroupInterface move_group(
        node,
        "manipulator"
    );

    const std::string eef_link =
        move_group.getEndEffectorLink();

    const std::string frame_id =
        "world";


    while (!switch_client->wait_for_service(
        std::chrono::seconds(1)))
    {
        if (!rclcpp::ok())
            return 0;

        RCLCPP_INFO(
            node->get_logger(),
            "Waiting for servo_node..."
        );
    }


    // ------------------------------------------------------------------------
    // Initial mode
    // ------------------------------------------------------------------------

    ControlMode current_mode =
        ControlMode::POSE;

    setServoMode(
        switch_client,
        current_mode,
        node->get_logger()
    );


    RCLCPP_INFO(
        node->get_logger(),
        "Ready.  'm' MoCap  | 'q' quit"
    );


    rclcpp::Rate loop_rate(100);


    // ========================================================================
    // Main control loop
    // ========================================================================

    while (rclcpp::ok())
    {
        int key = get_key();

        if (key == 'q')
            break;


        // --------------------------------------------------------------------
        // Toggle mocap tracking
        // --------------------------------------------------------------------

        if (key == 'm')
        {
            mocap_set = !mocap_set;

            is_baseline_set = false;

            RCLCPP_INFO(
                node->get_logger(),
                "MoCap tracking: %s",
                mocap_set ? "ON" : "OFF"
            );
        }


        // --------------------------------------------------------------------
        // Execute tracking
        // --------------------------------------------------------------------

        if (mocap_set && mocap_rec)
        {
            geometry_msgs::msg::Pose current_robot =
                move_group.getCurrentPose(eef_link).pose;


            State local;

            {
                std::lock_guard<std::mutex> lock(f_mutex);

                local = filter_state;
            }


            // ----------------------------------------------------------------
            // Establish tracking baseline
            // ----------------------------------------------------------------

            if (!is_baseline_set)
            {
                if (std::abs(current_robot.position.x) > 0.0001)
                {
                    start_rob  = current_robot;
                    start_mocap = local.pose;

                    is_baseline_set = true;
                }
            }


            // ----------------------------------------------------------------
            // Track mocap relative to baseline
            // ----------------------------------------------------------------

            else
            {
                // ------------------------------------------------------------
                // Translation delta
                // ------------------------------------------------------------

                const double dx =
                    local.pose.position.x -
                    start_mocap.position.x;

                const double dy =
                    local.pose.position.y -
                    start_mocap.position.y;

                const double dz =
                    local.pose.position.z -
                    start_mocap.position.z;


                tf2::Vector3 delta_ros(
                    dx,
                    dy,
                    dz
                );


                // ------------------------------------------------------------
                // Orientation delta
                // ------------------------------------------------------------

                tf2::Quaternion q_m_start;
                tf2::Quaternion q_m_curr;
                tf2::Quaternion q_r_start;

                tf2::fromMsg(
                    start_mocap.orientation,
                    q_m_start
                );

                tf2::fromMsg(
                    local.pose.orientation,
                    q_m_curr
                );

                tf2::fromMsg(
                    start_rob.orientation,
                    q_r_start
                );


                // Relative mocap rotation
                tf2::Quaternion q_delta =
                    q_m_start.inverse() *
                    q_m_curr;


                // ------------------------------------------------------------
                // Preserve the original RPY mapping used by the tracker.
                // ------------------------------------------------------------

                tf2::Matrix3x3 m_delta(q_delta);

                double m_roll;
                double m_pitch;
                double m_yaw;

                m_delta.getRPY(
                    m_roll,
                    m_pitch,
                    m_yaw
                );


                tf2::Quaternion q_delta_mapped;

                q_delta_mapped.setRPY(
                    m_roll,
                    m_pitch,
                    m_yaw
                );


                // Apply mocap delta to robot's starting orientation.
                tf2::Quaternion q_final =
                    (
                        q_r_start *
                        q_delta_mapped
                    ).normalized();


                // ------------------------------------------------------------
                // Pose command
                // ------------------------------------------------------------

                if (current_mode == ControlMode::POSE)
                {
                    geometry_msgs::msg::PoseStamped cmd;

                    cmd.header.stamp =
                        node->now();

                    cmd.header.frame_id =
                        frame_id;


                    cmd.pose.position.x =
                        start_rob.position.x +
                        delta_ros.x();

                    cmd.pose.position.y =
                        start_rob.position.y +
                        delta_ros.y();

                    cmd.pose.position.z =
                        start_rob.position.z +
                        delta_ros.z();


                    cmd.pose.orientation =
                        tf2::toMsg(q_final);


                    pose_pub->publish(cmd);
                }


                // ------------------------------------------------------------
                // Console diagnostic
                // ------------------------------------------------------------

                tf2::Matrix3x3 m(q_final);

                double r;
                double p;
                double y;

                m.getRPY(
                    r,
                    p,
                    y
                );

 
                std::cout
                    << "\r["
                    << modeName(current_mode)
                    << "]"

                    << " RPY: R:"
                    << std::fixed
                    << std::setprecision(1)
                    << r * 57.3

                    << " P:"
                    << p * 57.3

                    << " Y:"
                    << y * 57.3

                    << " | LinVel:"
                    << std::setprecision(3)
                    << local.lin_vel.norm()

                    << " AngVel:"
                    << local.ang_vel.norm()

                    << "   "
                    << std::flush;
            }
        }


        loop_rate.sleep();
    }


    // ------------------------------------------------------------------------
    // Shutdown
    // ------------------------------------------------------------------------

    rclcpp::shutdown();

    spinner.join();

    return 0;
}