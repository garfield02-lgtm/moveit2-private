#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit_msgs/srv/servo_command_type.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <Eigen/Dense>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>
#include <iomanip>
#include <mutex>

using namespace Eigen;
enum class ControlMode { POSE, TWIST };
static const char* modeName(ControlMode m) {
    return m == ControlMode::POSE ? "POSE" : "TWIST";
}
static int modeToServoType(ControlMode m) {
    using R = moveit_msgs::srv::ServoCommandType::Request;
    return m == ControlMode::POSE ? R::POSE : R::TWIST;
}
class filter {
 //IAEKF-VB filter, from Fu et Al paper. `
 public: 
 const static int meas_model_dims = 7; // measurment model Zk dimensions
 const static int state_model_dims = 13; //dimensions for state model Xk
 constexpr static double tuning = 1e-6;
 constexpr static double tuning2 = 1e-3;
 //const static double dof = [1.0,5.0]; //[a,b]
 constexpr static double dof_a = 1.0;
 constexpr static double dof_b = 5.0;
 
 constexpr static float starting_forget  = 0.96;
 VectorXd X; //state vector (column vector)
 MatrixXd P; //state estimate covariance matrix 
 MatrixXd Q; //process noise matrix 
 MatrixXd Uh; // scale
 MatrixXd Th; 
 double th;
 double p; //rho(forgetting factor)
 double tau = 6.0;
 double uh; //dof

 //filter, predict, and update functions
 filter()
 {
     X  = VectorXd::Zero(state_model_dims) * 0.01;
     X(3) = 1.0;
     P = MatrixXd::Identity(state_model_dims,state_model_dims)*tuning;
     th = 0.0;
     Th = MatrixXd::Zero(state_model_dims,state_model_dims);
     uh = dof_b + meas_model_dims +1.1;
     Uh = MatrixXd::Identity(meas_model_dims,meas_model_dims) * tuning2 *(uh-dof_b -1.0);

 }


 //predict
 void covariance_prediction(double time)
 {
    //get velocity from position 
    X.segment(0,3) = X.segment(0,3) + X.segment(7,3) * time;
    Quaterniond angvel(X(3),X(4),X(5),X(6));
    Vector3d w = X.segment(10,3);
    Quaterniond delta_ang_vel(1.0,0.5*w.x()*time,0.5*w.y()*time,0.5*w.z()*time);
    Quaterniond next_vel = (angvel*delta_ang_vel).normalized();
    X.segment(3,4) << next_vel.w(), next_vel.x(), next_vel.y(), next_vel.z();


    MatrixXd jacobian = MatrixXd::Identity(state_model_dims,state_model_dims);
    jacobian.block<3,3>(0,7) = Matrix3d::Identity()*time;
    MatrixXd Q = MatrixXd::Identity(state_model_dims,state_model_dims) *tuning;
    MatrixXd cov = jacobian * P *jacobian.transpose() + Q;
    uh = p*(uh - dof_b -1.0) +dof_b +1.0;
    Uh = p*Uh;
    th = dof_a +tau +1.0;
    Th = tau *cov;

    P = cov;
}
void meas_update(VectorXd& Zb)
{
MatrixXd meas_jacob = MatrixXd::Zero(meas_model_dims,state_model_dims);
meas_jacob.block(0,0,meas_model_dims,meas_model_dims) = MatrixXd::Identity(meas_model_dims,meas_model_dims);
double th_old = th;
double uh_old = uh;
double denom;
MatrixXd Uh_old = Uh;
MatrixXd Th_old = Th;
VectorXd X_old = X;
MatrixXd P_old = P; 
VectorXd X_new = X;
MatrixXd P_new = P; 
MatrixXd Ph;
MatrixXd Bt;
VectorXd innov;

MatrixXd meas_noise_covariance;
double th_wishart = th_old;
MatrixXd Th_wishart = Th_old;
double uh_wishart = uh_old;
MatrixXd Uh_wishart = Uh_old;
MatrixXd kalman_gain;

int i = 0;
for(i=0;i<5;i++){
VectorXd X_temp = X_new;
MatrixXd At = P_new + (X_new - X_old)*((X_new - X_old).transpose());
th_wishart = th_old+1;
denom = th_wishart -dof_a - 1.0;
Th_wishart = At + Th_old;
Ph = Th_wishart / denom;
innov = Zb - meas_jacob * X_new;
Bt = meas_jacob *P_new*meas_jacob.transpose()+innov*innov.transpose();
uh_wishart = uh_old +1;
Uh_wishart = Bt+Uh_old;
meas_noise_covariance = (Uh_wishart)/(uh_wishart - dof_b -1); //36
kalman_gain = Ph*meas_jacob.transpose()*(meas_jacob*Ph*meas_jacob.transpose() + meas_noise_covariance).inverse();
X_new = X_old + kalman_gain*(Zb-meas_jacob*X_old);
P_new = (MatrixXd::Identity(state_model_dims,state_model_dims) - kalman_gain*meas_jacob)*Ph;
X_new.segment(3,4).normalize();

if((X_new - X_old).norm()<=tuning) break;
}
P = P_new;
X = X_new;

th = th_wishart;
Th = Th_wishart;
uh = uh_wishart;
Uh = Uh_wishart;
}
Vector3d getAngularVelocity() const {return X.segment(10,3);}
Vector3d getLinearVelocity() const {return X.segment(7,3);}
};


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

struct State{
    geometry_msgs::msg::Pose pose;
    Vector3d lin_vel = Vector3d::Zero();
    Vector3d ang_vel = Vector3d::Zero();
};
    State filter_state;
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
static double clamp(double velocity, double max_vel)
{
    return std::max(-max_vel,std::min(max_vel,velocity));
}
tf2::Quaternion applyAngularVelocity(const tf2::Quaternion& q,
 const Vector3d& omega, double time)
 {
    double angle = omega.norm()*time;
    if (angle <1e-9) return q;
    Vector3d axis = omega /omega.norm();
    tf2::Quaternion dq;
    dq.setRotation(tf2::Vector3(axis.x(), axis.y(), axis.z()), angle);
    return (q*dq).normalized();
 }
 Vector3d quaternionError(const tf2::Quaternion& qd, const tf2::Quaternion& qc)
 {
    tf2::Quaternion qe = qc.inverse() *qd;
    if(qe.w()<0)
    
        qe = tf2::Quaternion(-qe.x(),-qe.y(),-qe.z(),-qe.w());
        double angle = 2.0 * std::acos(std::clamp(qe.w(),-1.0,1.0));
        double s = std::sqrt(1.0-qe.w()*qe.w());
        if(s<1e-6) return Vector3d::Zero();
        return Vector3d(qe.x()/s,qe.y()/s,qe.z()/s) *angle;
    
 }

 void setServoMode(rclcpp::Client<moveit_msgs::srv::ServoCommandType>::SharedPtr client,
                     ControlMode mode, rclcpp::Logger logger)
    {
      auto req = std::make_shared<moveit_msgs::srv::ServoCommandType::Request>();
    req->command_type = modeToServoType(mode);
    client->async_send_request(req,
        [mode, logger](rclcpp::Client<moveit_msgs::srv::ServoCommandType>::SharedFuture) {
            RCLCPP_INFO(logger, "Servo set to %s mode", modeName(mode));
        });
}

void mocap_cb(const geometry_msgs::msg::PoseStamped::SharedPtr msg )
{
    std::lock_guard<std::mutex> lock(f_mutex);

    if(!filter_init)
    {
      robot_filter.X.segment(0,3) << msg->pose.position.x,
                                 msg->pose.position.y,
                                 msg->pose.position.z;
      robot_filter.X.segment(3,4) << 
    msg->pose.orientation.w,
    msg->pose.orientation.x,
    msg->pose.orientation.y,
    msg->pose.orientation.z;
      last_f_time = msg->header.stamp;
      filter_init = true;
        return;
    }
    double deltat = (rclcpp::Time(msg->header.stamp) - last_f_time).seconds();
    if(deltat<=0 ) return;
    robot_filter.covariance_prediction(deltat);
    VectorXd z(7);
    z << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z,
     msg->pose.orientation.w, msg->pose.orientation.x,
     msg->pose.orientation.y, msg->pose.orientation.z;
    robot_filter.meas_update(z);
    last_f_time = msg->header.stamp;
    filter_state.pose.position.x    =robot_filter.X(0);
    filter_state.pose.position.y    =robot_filter.X(1);
    filter_state.pose.position.z    =robot_filter.X(2);
    filter_state.pose.orientation.w =robot_filter.X(3);
    filter_state.pose.orientation.x =robot_filter.X(4);
    filter_state.pose.orientation.y =robot_filter.X(5);
    filter_state.pose.orientation.z =robot_filter.X(6);
    filter_state.lin_vel            =robot_filter.getLinearVelocity();
    filter_state.ang_vel            =robot_filter.getAngularVelocity();
    mocap_rec = true; //got mocap
}

int main(int argc, char* argv[]) {
  rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("mocap_vbaiekf_servo");

    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
    executor.add_node(node);
    std::thread spinner([&executor]() { executor.spin(); });

    auto mocap_sub = node->create_subscription<geometry_msgs::msg::PoseStamped>(
        "/target_pose", 10, mocap_cb);

    auto pose_pub  = node->create_publisher<geometry_msgs::msg::PoseStamped>(
        "/servo_node/pose_target_cmds", 10);
    auto twist_pub = node->create_publisher<geometry_msgs::msg::TwistStamped>(
        "/servo_node/delta_twist_cmds", 10);

    auto switch_client = node->create_client<moveit_msgs::srv::ServoCommandType>(
        "servo_node/switch_command_type");

    moveit::planning_interface::MoveGroupInterface move_group(node, "arm");
    const std::string eef_link = move_group.getEndEffectorLink();
    const std::string frame_id = "world";
     while (!switch_client->wait_for_service(std::chrono::seconds(1))) {
        if (!rclcpp::ok()) return 0;
        RCLCPP_INFO(node->get_logger(), "Waiting for servo_node...");
    }

    ControlMode current_mode = ControlMode::POSE;
    setServoMode(switch_client, current_mode, node->get_logger());
        RCLCPP_INFO(node->get_logger(),
        "Ready.  'm' MoCap  | 'q' quit");
     rclcpp::Rate loop_rate(100);
    while (rclcpp::ok()) {
        int key = get_key();
        if (key == 'q') break;

        if (key == 'm') {
            mocap_set = !mocap_set;
            is_baseline_set  = false;
            RCLCPP_INFO(node->get_logger(),
                "MoCap tracking: %s", mocap_set ? "ON" : "OFF");
        }
        if (mocap_set && mocap_rec) {
            geometry_msgs::msg::Pose current_robot =
                move_group.getCurrentPose(eef_link).pose;

            State local;
            {
                std::lock_guard<std::mutex> lock(f_mutex);
                local = filter_state;
            }

            if (!is_baseline_set) {
                if (std::abs(current_robot.position.x) > 0.0001) {
                    start_rob = current_robot;
                    start_mocap = local.pose;
                    is_baseline_set = true;
                }
            } else {
               
                double dx = local.pose.position.x - start_mocap.position.x;
                double dy = local.pose.position.y - start_mocap.position.y;
                double dz = local.pose.position.z - start_mocap.position.z;
                tf2::Vector3 delta_ros(dx, -dz, dy);
                tf2::Quaternion q_m_start, q_m_curr, q_r_start;
                tf2::fromMsg(start_mocap.orientation, q_m_start);
                tf2::fromMsg(local.pose.orientation,    q_m_curr);
                tf2::fromMsg(start_rob.orientation, q_r_start);
                tf2::Quaternion q_delta = q_m_start.inverse() * q_m_curr;
                tf2::Matrix3x3 m_delta(q_delta);
                double m_roll, m_pitch, m_yaw;
                m_delta.getRPY(m_roll, m_pitch, m_yaw);
                tf2::Quaternion q_delta_mapped;
                q_delta_mapped.setRPY(m_roll, m_pitch, m_yaw);
                tf2::Quaternion q_final = (q_r_start * q_delta_mapped).normalized();
                if (current_mode == ControlMode::POSE) {
                    geometry_msgs::msg::PoseStamped cmd;
                    cmd.header.stamp    = node->now();
                    cmd.header.frame_id = frame_id;
                    cmd.pose.position.x = start_rob.position.x + delta_ros.x();
                    cmd.pose.position.y = start_rob.position.y + delta_ros.y();
                    cmd.pose.position.z = start_rob.position.z + delta_ros.z();
                    cmd.pose.orientation = tf2::toMsg(q_final);
                    pose_pub->publish(cmd);
                }
                tf2::Matrix3x3 m(q_final);
                double r, p, y;
                m.getRPY(r, p, y);
                std::cout << "\r[" << modeName(current_mode) << "]"
                          << " RPY: R:" << std::fixed << std::setprecision(1)
                          << r * 57.3 << " P:" << p * 57.3 << " Y:" << y * 57.3
                          << " | LinVel:" << std::setprecision(3)
                          << local.lin_vel.norm()
                          << " AngVel:" << local.ang_vel.norm()
                          << "   " << std::flush;
            }
        }
        loop_rate.sleep();
          rclcpp::shutdown();
    spinner.join();
    return 0;
}
}