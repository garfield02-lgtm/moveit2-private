// filter_eval_node.cpp
//
// Observe what filtering does to a mocap stream. No MoveIt, no servo, nothing is
// commanded: the node only listens, filters, measures and reports.
//
//   live mode      : subscribes to a PoseStamped topic (default /target_pose)
//   synthetic mode : generates a known trajectory + noise + outliers, so errors can
//                    be measured against ground truth (-p synthetic:=true)
//
// Each measurement goes through, side by side:
//   RAW (finite-difference twist) | standard KF (fixed R) | IAEKF-VB (adaptive R and P)
//
// Publishes (namespace = node name, /filter_eval/...):
//   kf/pose, vb/pose               geometry_msgs/PoseStamped
//   raw/twist, kf/twist, vb/twist  geometry_msgs/TwistStamped   (angular part is body-frame)
//   meas/pose, truth/pose, truth/twist   (synthetic mode only)
// Prints a metrics table every report_period_s, optionally logs every sample to CSV.

#include <chrono>
#include <fstream>
#include <memory>
#include <string>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rclcpp/rclcpp.hpp>

#include "moveit_servo/filter_eval.hpp"

using geometry_msgs::msg::PoseStamped;
using geometry_msgs::msg::TwistStamped;

class FilterEvalNode : public rclcpp::Node {
 public:
  FilterEvalNode() : Node("filter_eval") {
    // ---- parameters -------------------------------------------------------
    fe::FilterParams fp;

    fp.q_pos = declare_parameter<double>("q_pos", fp.q_pos);
    fp.q_quat = declare_parameter<double>("q_quat", fp.q_quat);
    fp.q_vel = declare_parameter<double>("q_vel", fp.q_vel);
    fp.q_angvel = declare_parameter<double>("q_angvel", fp.q_angvel);

    // Preserve the existing single ROS parameter `p0` while applying it
    // separately to each state block in the corrected FilterParams.
    const double p0 = declare_parameter<double>("p0", fp.p0_pos);
    fp.p0_pos = p0;
    fp.p0_quat = p0;
    fp.p0_vel = p0;
    fp.p0_angvel = p0;

    fp.r_pos = declare_parameter<double>("kf.r_pos", fp.r_pos);
    fp.r_quat = declare_parameter<double>("kf.r_quat", fp.r_quat);

    // Preserve the existing single ROS parameter `vb.r0` while applying it
    // separately to the position and quaternion measurement blocks.
    const double vb_r0 = declare_parameter<double>("vb.r0", fp.vb_r0_pos);
    fp.vb_r0_pos = vb_r0;
    fp.vb_r0_quat = vb_r0;

    fp.vb_forget = declare_parameter<double>("vb.forget", fp.vb_forget);
    fp.vb_tau = declare_parameter<double>("vb.tau", fp.vb_tau);
    fp.vb_dof_a = declare_parameter<double>("vb.dof_a", fp.vb_dof_a);
    fp.vb_dof_b = declare_parameter<double>("vb.dof_b", fp.vb_dof_b);
    fp.vb_max_iter =
        static_cast<int>(declare_parameter<int>("vb.max_iter", fp.vb_max_iter));
    fp.vb_tol = declare_parameter<double>("vb.tol", fp.vb_tol);

    synthetic_ = declare_parameter<bool>("synthetic", false);
    const std::string topic =
        declare_parameter<std::string>("mocap_topic", "/target_pose");
    const double window_s =
        declare_parameter<double>("window_s", 1.0);
    const double report_s =
        declare_parameter<double>("report_period_s", 1.0);
    const double max_dt =
        declare_parameter<double>("max_dt", 0.5);
    const std::string csv_path =
        declare_parameter<std::string>("csv_path", "/home/joshua/workspace/ros2_kortex_ws/src/moveit2/moveit_ros/moveit_servo/demos/filter_data/filter_data.csv");
    frame_id_ =
        declare_parameter<std::string>("frame_id", "world");

    fe::SynthParams sp;
    sp.rate_hz =
        declare_parameter<double>("synth.rate_hz", sp.rate_hz);
    sp.sigma_pos =
        declare_parameter<double>("synth.sigma_pos", sp.sigma_pos);
    sp.sigma_ang =
        declare_parameter<double>("synth.sigma_ang", sp.sigma_ang);
    sp.outlier_prob =
        declare_parameter<double>("synth.outlier_prob", sp.outlier_prob);
    sp.outlier_pos =
        declare_parameter<double>("synth.outlier_pos", sp.outlier_pos);
    sp.outlier_ang =
        declare_parameter<double>("synth.outlier_ang", sp.outlier_ang);
    sp.noise_jump_time =
        declare_parameter<double>("synth.noise_jump_time", sp.noise_jump_time);
    sp.noise_jump_gain =
        declare_parameter<double>("synth.noise_jump_gain", sp.noise_jump_gain);
    sp.seed = static_cast<unsigned>(
        declare_parameter<int>("synth.seed", static_cast<int>(sp.seed)));

    eval_ = std::make_unique<fe::Evaluator>(fp, window_s, max_dt);

    // ---- publishers -------------------------------------------------------
    pub_kf_pose_ =
        create_publisher<PoseStamped>("~/kf/pose", 10);
    pub_vb_pose_ =
        create_publisher<PoseStamped>("~/vb/pose", 10);
    pub_raw_twist_ =
        create_publisher<TwistStamped>("~/raw/twist", 10);
    pub_kf_twist_ =
        create_publisher<TwistStamped>("~/kf/twist", 10);
    pub_vb_twist_ =
        create_publisher<TwistStamped>("~/vb/twist", 10);

    // ---- CSV --------------------------------------------------------------
    if (!csv_path.empty()) {
      csv_.open(csv_path);

      if (csv_) {
        csv_ << fe::csvHeader();
        RCLCPP_INFO(
            get_logger(),
            "Logging samples to %s",
            csv_path.c_str());
      } else {
        RCLCPP_ERROR(
            get_logger(),
            "Could not open csv_path '%s'",
            csv_path.c_str());
      }
    }

    // ---- input ------------------------------------------------------------
    if (synthetic_) {
      pub_meas_pose_ =
          create_publisher<PoseStamped>("~/meas/pose", 10);
      pub_truth_pose_ =
          create_publisher<PoseStamped>("~/truth/pose", 10);
      pub_truth_twist_ =
          create_publisher<TwistStamped>("~/truth/twist", 10);

      synth_ = std::make_unique<fe::SyntheticSource>(sp);

      gen_timer_ = create_wall_timer(
          std::chrono::duration<double>(1.0 / sp.rate_hz),
          [this]() { onSynthTick(); });

      RCLCPP_INFO(
          get_logger(),
          "Synthetic mode: %.0f Hz, sigma_pos %.2g m, outliers %.1f%%",
          sp.rate_hz,
          sp.sigma_pos,
          100.0 * sp.outlier_prob);
    } else {
      // SensorDataQoS (best-effort) connects to both reliable and best-effort
      // mocap drivers.
      sub_ = create_subscription<PoseStamped>(
          topic,
          rclcpp::SensorDataQoS(),
          [this](PoseStamped::SharedPtr msg) {
            onMocap(*msg);
          });

      RCLCPP_INFO(
          get_logger(),
          "Live mode: listening on %s",
          topic.c_str());
    }

    report_timer_ = create_wall_timer(
        std::chrono::duration<double>(report_s),
        [this]() { onReport(); });
  }

 private:
  // ---- input handlers -------------------------------------------------------

  void onMocap(const PoseStamped& msg) {
    const auto& o = msg.pose.orientation;

    handle(
        rclcpp::Time(msg.header.stamp).seconds(),
        msg.header.stamp,
        msg.header.frame_id.empty() ? frame_id_ : msg.header.frame_id,
        Eigen::Vector3d(
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z),
        Eigen::Quaterniond(
            o.w,
            o.x,
            o.y,
            o.z),
        nullptr,
        false);
  }

  void onSynthTick() {
    const auto f = synth_->next();
    const auto stamp = now();

    pub_meas_pose_->publish(
        makePose(stamp, f.p, f.q));

    pub_truth_pose_->publish(
        makePose(stamp, f.truth.p, f.truth.q));

    pub_truth_twist_->publish(
        makeTwist(stamp, f.truth.v, f.truth.w));

    handle(
        f.t,
        stamp,
        frame_id_,
        f.p,
        f.q,
        &f.truth,
        f.outlier);
  }

  void handle(
      double t,
      const builtin_interfaces::msg::Time& stamp,
      const std::string& frame,
      const Eigen::Vector3d& p,
      const Eigen::Quaterniond& q,
      const fe::Channel* truth,
      bool outlier) {
    fe::Sample s;

    if (!eval_->process(
            t,
            p,
            q,
            truth,
            outlier,
            &s)) {
      return;
    }

    if (frame != frame_id_) {
      frame_id_ = frame;
    }

    pub_kf_pose_->publish(
        makePose(stamp, s.kf.p, s.kf.q));

    pub_vb_pose_->publish(
        makePose(stamp, s.vb.p, s.vb.q));

    pub_raw_twist_->publish(
        makeTwist(stamp, s.raw.v, s.raw.w));

    pub_kf_twist_->publish(
        makeTwist(stamp, s.kf.v, s.kf.w));

    pub_vb_twist_->publish(
        makeTwist(stamp, s.vb.v, s.vb.w));

    if (csv_) {
      csv_ << fe::csvRow(s);
    }
  }

  void onReport() {
    if (csv_) {
      csv_.flush();
    }

    const fe::Report r = eval_->report();

    if (r.n < 10) {
      RCLCPP_INFO(
          get_logger(),
          "Waiting for data (%zu samples so far)...",
          r.n);
      return;
    }

    RCLCPP_INFO(
        get_logger(),
        "\n%s",
        fe::formatReport(r, synthetic_).c_str());
  }

  // ---- message helpers --------------------------------------------------------

  PoseStamped makePose(
      const builtin_interfaces::msg::Time& stamp,
      const Eigen::Vector3d& p,
      const Eigen::Quaterniond& q) const {
    PoseStamped m;

    m.header.stamp = stamp;
    m.header.frame_id = frame_id_;

    m.pose.position.x = p.x();
    m.pose.position.y = p.y();
    m.pose.position.z = p.z();

    m.pose.orientation.w = q.w();
    m.pose.orientation.x = q.x();
    m.pose.orientation.y = q.y();
    m.pose.orientation.z = q.z();

    return m;
  }

  TwistStamped makeTwist(
      const builtin_interfaces::msg::Time& stamp,
      const Eigen::Vector3d& v,
      const Eigen::Vector3d& w) const {
    TwistStamped m;

    m.header.stamp = stamp;
    m.header.frame_id = frame_id_;

    m.twist.linear.x = v.x();
    m.twist.linear.y = v.y();
    m.twist.linear.z = v.z();

    m.twist.angular.x = w.x();  // body-frame angular velocity
    m.twist.angular.y = w.y();
    m.twist.angular.z = w.z();

    return m;
  }

  bool synthetic_ = false;
  std::string frame_id_;

  std::unique_ptr<fe::Evaluator> eval_;
  std::unique_ptr<fe::SyntheticSource> synth_;

  std::ofstream csv_;

  rclcpp::Subscription<PoseStamped>::SharedPtr sub_;

  rclcpp::Publisher<PoseStamped>::SharedPtr
      pub_kf_pose_,
      pub_vb_pose_,
      pub_meas_pose_,
      pub_truth_pose_;

  rclcpp::Publisher<TwistStamped>::SharedPtr
      pub_raw_twist_,
      pub_kf_twist_,
      pub_vb_twist_,
      pub_truth_twist_;

  rclcpp::TimerBase::SharedPtr
      gen_timer_,
      report_timer_;
};

int main(int argc, char* argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<FilterEvalNode>());
  rclcpp::shutdown();
  return 0;
}