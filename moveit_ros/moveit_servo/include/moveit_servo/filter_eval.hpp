// filter_eval_core.hpp
//
// ROS-free core for comparing three views of the same mocap stream:
//   RAW : the measurement itself (velocities by finite difference)
//   KF  : standard linear Kalman filter, fixed R
//   VB  : IAEKF-VB (Fu et al.), adaptive P (inverse-Wishart) and adaptive R
//
// KF and VB share exactly the same state model, Jacobian, Q, P0 and H, so any
// difference in the output comes from the update step and the adaptive VB
// covariance estimation. The VB implementation follows Fu et al. Eqs. 14-18,
// 22, 24-25, 27, 29-32, and 35-40 / Algorithm 1.
//
// State x (13):  [ p(3) | q(4: w,x,y,z) | v(3) | w(3) ]     w = body-frame angular rate
// Meas  z (7):   [ p(3) | q(4: w,x,y,z) ]
//
// Requires C++17 (Eigen fixed-size aligned members inside std::deque).
#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fe {

using Eigen::Matrix;
using Eigen::Matrix3d;
using Eigen::Quaterniond;
using Eigen::Vector3d;

constexpr int NX = 13;
constexpr int NZ = 7;
using VecX = Matrix<double, NX, 1>;
using MatX = Matrix<double, NX, NX>;
using VecZ = Matrix<double, NZ, 1>;
using MatZ = Matrix<double, NZ, NZ>;
using MatH = Matrix<double, NZ, NX>;
using MatK = Matrix<double, NX, NZ>;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kRad2Deg = 57.29577951308232;

// ----------------------------------------------------------------------------
// Parameters
// ----------------------------------------------------------------------------
struct FilterParams {
  // Shared by both filters. Q is a per-step variance (not scaled by dt).
  // Keep separate entries because position [m], quaternion [unitless], linear
  // velocity [m/s], and angular velocity [rad/s] have different units.
  //
  // The original node used 1e-6 for every diagonal entry. With that, the VB
  // filter can become over-confident in the motion model and inflate R. These
  // defaults preserve the previously tuned values while making the units explicit.
  double q_pos = 1e-7;
  double q_quat = 1e-7;
  double q_vel = 1e-4;
  double q_angvel = 1e-4;

  // Initial state covariance, also shared by KF and VB.
  double p0_pos = 1e-4;
  double p0_quat = 1e-4;
  double p0_vel = 1e-4;
  double p0_angvel = 1e-4;

  // Standard KF only: fixed measurement-noise variances.
  double r_pos = 1e-6;   // m^2
  double r_quat = 1e-6;  // quaternion-component^2

  // IAEKF-VB only. Keep separate initial measurement variances for position
  // and quaternion because they are different physical quantities.
  // Defaults match the KF measurement covariance so the comparison starts fairly.
  double vb_r0_pos = 1e-6;
  double vb_r0_quat = 1e-6;
  double vb_forget = 0.996;   // rho, forgetting factor
  double vb_tau = 6.0;       // tuning parameter for the P prior
  double vb_dof_a = 1.0;     // inverse-Wishart dof offsets
  double vb_dof_b = 5.0;
  int vb_max_iter = 5;
  double vb_tol = 1e-6;      // stop when successive iterates differ by less than this
};

// ----------------------------------------------------------------------------
// Filter base: shared kinematic model + predict
// ----------------------------------------------------------------------------
class PoseFilter {
 public:
  explicit PoseFilter(const FilterParams& fp) : fp_(fp) {
    H_.setZero();
    H_.block<NZ, NZ>(0, 0).setIdentity();
    VecX qd;
    qd << fp.q_pos, fp.q_pos, fp.q_pos,                       //
        fp.q_quat, fp.q_quat, fp.q_quat, fp.q_quat,           //
        fp.q_vel, fp.q_vel, fp.q_vel,                         //
        fp.q_angvel, fp.q_angvel, fp.q_angvel;
    Q_ = qd.asDiagonal();
    x_.setZero();
    x_(3) = 1.0;
    P_.setZero();
    P_.block<3, 3>(0, 0).setIdentity();
    P_.block<3, 3>(0, 0) *= fp.p0_pos;
    P_.block<4, 4>(3, 3).setIdentity();
    P_.block<4, 4>(3, 3) *= fp.p0_quat;
    P_.block<3, 3>(7, 7).setIdentity();
    P_.block<3, 3>(7, 7) *= fp.p0_vel;
    P_.block<3, 3>(10, 10).setIdentity();
    P_.block<3, 3>(10, 10) *= fp.p0_angvel;
  }
  virtual ~PoseFilter() = default;

  virtual const char* name() const = 0;
  // The measurement-noise covariance the filter is *currently* assuming.
  virtual MatZ measurementNoise() const = 0;

  void initialise(const Vector3d& p, const Quaterniond& q) {
    x_.setZero();
    x_.head<3>() = p;
    x_.segment<4>(3) << q.w(), q.x(), q.y(), q.z();
    P_.setZero();
    P_.block<3, 3>(0, 0).setIdentity();
    P_.block<3, 3>(0, 0) *= fp_.p0_pos;
    P_.block<4, 4>(3, 3).setIdentity();
    P_.block<4, 4>(3, 3) *= fp_.p0_quat;
    P_.block<3, 3>(7, 7).setIdentity();
    P_.block<3, 3>(7, 7) *= fp_.p0_vel;
    P_.block<3, 3>(10, 10).setIdentity();
    P_.block<3, 3>(10, 10) *= fp_.p0_angvel;
    onInitialise();
  }

  // Constant-velocity / constant-angular-rate prediction.
  void predict(double dt) {
    if (!std::isfinite(dt) || dt <= 0.0) return;
    const Quaterniond q(x_(3), x_(4), x_(5), x_(6));
    const Vector3d w = x_.segment<3>(10);
    const Vector3d a = 0.5 * dt * w;  // half-angle increment

    // Jacobian F, linearised about the pre-prediction state.
    MatX F = MatX::Identity();
    F.block<3, 3>(0, 7) = Matrix3d::Identity() * dt;
    // q_next = q (x) (1, a): d/dq is the right-multiplication matrix, d/dw = 0.5*dt*M(q)
    Matrix<double, 4, 4> Fq;
    Fq << 1, -a.x(), -a.y(), -a.z(),  //
        a.x(), 1, a.z(), -a.y(),      //
        a.y(), -a.z(), 1, a.x(),      //
        a.z(), a.y(), -a.x(), 1;
    Matrix<double, 4, 3> M;
    M << -q.x(), -q.y(), -q.z(),  //
        q.w(), -q.z(), q.y(),     //
        q.z(), q.w(), -q.x(),     //
        -q.y(), q.x(), q.w();
    F.block<4, 4>(3, 3) = Fq;
    F.block<4, 3>(3, 10) = 0.5 * dt * M;

    // State propagation (nonlinear; F is only used for the covariance).
    x_.head<3>() += x_.segment<3>(7) * dt;
    const Quaterniond dq(1.0, a.x(), a.y(), a.z());
    const Quaterniond qn = (q * dq).normalized();
    x_.segment<4>(3) << qn.w(), qn.x(), qn.y(), qn.z();

    P_ = F * P_ * F.transpose() + Q_;
    P_ = 0.5 * (P_ + P_.transpose());
    onPredict();
  }

  void update(const VecZ& z_in) {
    VecZ z = z_in;
    if (!z.allFinite()) return;

    // q and -q are the same rotation; keep the measurement in the state's hemisphere.
    const double qnorm = z.segment<4>(3).norm();
    if (qnorm < 1e-12) return;
    z.segment<4>(3) /= qnorm;
    if (z.segment<4>(3).dot(x_.segment<4>(3)) < 0.0) z.segment<4>(3) *= -1.0;
    innov_ = z - H_ * x_;
    doUpdate(z);
    x_.segment<4>(3).normalize();
    P_ = 0.5 * (P_ + P_.transpose());
  }

  Vector3d position() const { return x_.head<3>(); }
  Quaterniond orientation() const { return Quaterniond(x_(3), x_(4), x_(5), x_(6)); }
  Vector3d linearVelocity() const { return x_.segment<3>(7); }
  Vector3d angularVelocity() const { return x_.segment<3>(10); }
  double innovationPosNorm() const { return innov_.head<3>().norm(); }
  double measSigmaPos() const {
    const MatZ R = measurementNoise();
    return std::sqrt(R.topLeftCorner<3, 3>().trace() / 3.0);
  }

 protected:
  virtual void onInitialise() {}
  virtual void onPredict() {}
  virtual void doUpdate(const VecZ& z) = 0;

  FilterParams fp_;
  VecX x_;
  MatX P_, Q_;
  MatH H_;
  VecZ innov_ = VecZ::Zero();
};

// ----------------------------------------------------------------------------
// Standard Kalman filter (fixed R, Joseph-form covariance update)
// ----------------------------------------------------------------------------
class StandardKF : public PoseFilter {
 public:
  explicit StandardKF(const FilterParams& fp) : PoseFilter(fp) {
    VecZ rd;
    rd << fp.r_pos, fp.r_pos, fp.r_pos, fp.r_quat, fp.r_quat, fp.r_quat, fp.r_quat;
    R_ = rd.asDiagonal();
  }
  const char* name() const override { return "KF"; }
  MatZ measurementNoise() const override { return R_; }

 protected:
  void doUpdate(const VecZ& z) override {
    const MatZ S = H_ * P_ * H_.transpose() + R_;
    const Matrix<double, NZ, NX> KT = S.ldlt().solve(H_ * P_);  // S symmetric
    const MatK K = KT.transpose();                              // = P H^T S^-1
    x_ += K * (z - H_ * x_);
    const MatX IKH = MatX::Identity() - K * H_;
    P_ = IKH * P_ * IKH.transpose() + K * R_ * K.transpose();
  }

 private:
  MatZ R_;
};

// ----------------------------------------------------------------------------
// IAEKF-VB: iterated, adaptive EKF with variational-Bayes estimation of both the
// predicted state covariance (inverse-Wishart, params th/Th) and the measurement
// noise covariance (inverse-Wishart, params uh/Uh). Same algorithm as the original
// node; see the notes in the reply for the fixes.
// ----------------------------------------------------------------------------
class IAEKFVB : public PoseFilter {
 public:
  explicit IAEKFVB(const FilterParams& fp) : PoseFilter(fp) {}
  const char* name() const override { return "VB"; }
  MatZ measurementNoise() const override { return R_est_; }

 protected:
  void onInitialise() override {
    th_ = 0.0;
    Th_.setZero();

    // Choose the IW dof so the corresponding mean is well-defined. The
    // additional 1.1 is retained from the original implementation.
    uh_ = fp_.vb_dof_b + NZ + 1.1;

    // R is block-diagonal with physically meaningful initialization: metres^2
    // for position and quaternion-component^2 for orientation. A single scalar
    // R0 across all seven measurements would mix incompatible units.
    VecZ r0;
    r0 << fp_.vb_r0_pos, fp_.vb_r0_pos, fp_.vb_r0_pos,
        fp_.vb_r0_quat, fp_.vb_r0_quat, fp_.vb_r0_quat, fp_.vb_r0_quat;
    R_est_ = r0.asDiagonal();
    Uh_ = R_est_ * (uh_ - fp_.vb_dof_b - 1.0);
  }

  void onPredict() override {
    const double a = fp_.vb_dof_a, b = fp_.vb_dof_b, rho = fp_.vb_forget;
    uh_ = rho * (uh_ - b - 1.0) + b + 1.0;  // forget old measurement-noise evidence
    Uh_ = rho * Uh_;
    th_ = a + fp_.vb_tau + 1.0;             // re-seed P prior around the predicted P
    Th_ = fp_.vb_tau * P_;
  }

  void doUpdate(const VecZ& z) override {
    const double a = fp_.vb_dof_a, b = fp_.vb_dof_b;
    const double th_old = th_, uh_old = uh_;
    const MatX Th_old = Th_;
    const MatZ Uh_old = Uh_;
    const VecX x_prior = x_;

    VecX x_new = x_prior;
    MatX P_new = P_;
    double th_post = th_old, uh_post = uh_old;
    MatX Th_post = Th_old;
    MatZ Uh_post = Uh_old, R = R_est_;

    for (int it = 0; it < fp_.vb_max_iter; ++it) {
      const VecX x_prev_iter = x_new;

      // (1) state-covariance posterior:  P_hat = (Th + A) / (th + 1 - a - 1)
      const VecX dx = x_new - x_prior;
      const MatX A = P_new + dx * dx.transpose();
      th_post = th_old + 1.0;
      Th_post = A + Th_old;
      const MatX Ph = Th_post / (th_post - a - 1.0);

      // (2) measurement-noise posterior:  R = (Uh + B) / (uh + 1 - b - 1)
      const VecZ innov = z - H_ * x_new;
      const MatZ B = H_ * P_new * H_.transpose() + innov * innov.transpose();
      uh_post = uh_old + 1.0;
      Uh_post = B + Uh_old;
      R = Uh_post / (uh_post - b - 1.0);

      // (3) IEKF update (Fu et al., Eqs. 38-40). The state correction is
      // anchored to x_prior, as in Eq. 39, not to x_new from the previous
      // iteration. This is important for reproducing Algorithm 1.
      MatZ S = H_ * Ph * H_.transpose() + R;
      S = 0.5 * (S + S.transpose());
      Eigen::LDLT<MatZ> ldlt(S);
      if (ldlt.info() != Eigen::Success) {
        // Keep the iteration alive if round-off makes S marginally singular.
        // This is a numerical safeguard; it does not change the model.
        S += 1e-12 * MatZ::Identity();
        ldlt.compute(S);
      }
      if (ldlt.info() != Eigen::Success) return;

      const Matrix<double, NZ, NX> KT = ldlt.solve(H_ * Ph);
      const MatK K = KT.transpose();
      x_new = x_prior + K * (z - H_ * x_prior);

      // Eq. (40) is P = Ph - K H Ph. The Joseph-equivalent expression below
      // is algebraically the same in exact arithmetic but better preserves
      // symmetry/positive-semidefiniteness in finite precision.
      const MatX IKH = MatX::Identity() - K * H_;
      P_new = IKH * Ph * IKH.transpose() + K * R * K.transpose();
      P_new = 0.5 * (P_new + P_new.transpose());

      x_new.segment<4>(3).normalize();

      if ((x_new - x_prev_iter).norm() <= fp_.vb_tol) break;
    }

    x_ = x_new;
    P_ = P_new;
    th_ = th_post;
    Th_ = Th_post;
    uh_ = uh_post;
    Uh_ = Uh_post;
    R_est_ = R;
  }

 private:
  double th_ = 0.0, uh_ = 0.0;
  MatX Th_;
  MatZ Uh_, R_est_;
};

// ----------------------------------------------------------------------------
// Data containers
// ----------------------------------------------------------------------------
struct Channel {
  Vector3d p = Vector3d::Zero();
  Vector3d v = Vector3d::Zero();
  Vector3d w = Vector3d::Zero();  // body-frame angular velocity
  Quaterniond q = Quaterniond::Identity();
};

struct Sample {
  double t = 0.0;
  Channel raw, kf, vb, truth;  // raw v/w are finite differences
  bool has_truth = false;
  bool outlier = false;  // synthetic mode only
  double innov_kf = 0, innov_vb = 0;  // pre-fit |position innovation| [m]
  double rsig_kf = 0, rsig_vb = 0;    // sqrt(mean position variance of R in use) [m]
};

struct ChannelStats {
  // smoothness (no ground truth needed)
  double pos_acc_rms = kNaN;      // RMS of 2nd difference of position / dt^2  [m/s^2]
  double vel_step_rms = kNaN;     // RMS sample-to-sample change of linear velocity [m/s]
  double angvel_step_rms = kNaN;  // same for angular velocity [rad/s]
  // relation to raw
  double pos_dev_rms = kNaN;  // RMS distance to raw position [m]
  double ang_dev_rms = kNaN;  // RMS angle to raw orientation [rad]
  double lag_ms = kNaN;       // estimated delay relative to raw (needs motion)
  // versus truth (synthetic only)
  double pos_rmse = kNaN, pos_max = kNaN, ang_rmse = kNaN, vel_rmse = kNaN, angvel_rmse = kNaN;
};

struct Report {
  size_t n = 0;
  double span_s = 0, rate_hz = 0;
  bool has_truth = false;
  ChannelStats raw, kf, vb;
  double innov_kf = kNaN, innov_vb = kNaN, rsig_kf = kNaN, rsig_vb = kNaN;
};

// ----------------------------------------------------------------------------
// Metrics over a sliding window
// ----------------------------------------------------------------------------
inline double estimateLagMs(const std::deque<Sample>& win, Channel Sample::*ch) {
  const size_t n = win.size();
  if (n < 40) return kNaN;

  // Only meaningful if the target actually moved.
  Vector3d mean = Vector3d::Zero();
  for (const auto& s : win) mean += s.raw.p;
  mean /= static_cast<double>(n);
  double var = 0;
  for (const auto& s : win) var += (s.raw.p - mean).squaredNorm();
  constexpr double kMinMotion = 5e-3;  // m RMS spread
  if (std::sqrt(var / n) < kMinMotion) return kNaN;

  // filtered(k) ~= raw(k - s):  find s minimising the mean-square mismatch.
  const int S = static_cast<int>(std::min<size_t>(30, n / 4));
  std::vector<double> err(S + 1, 0.0);
  for (int s = 0; s <= S; ++s) {
    double e = 0;
    for (size_t k = s; k < n; ++k) e += ((win[k].*ch).p - win[k - s].raw.p).squaredNorm();
    err[s] = e / static_cast<double>(n - s);
  }
  int best = static_cast<int>(std::min_element(err.begin(), err.end()) - err.begin());
  double lag = best;
  if (best > 0 && best < S) {  // parabolic sub-sample refinement
    const double y0 = err[best - 1], y1 = err[best], y2 = err[best + 1];
    const double den = y0 - 2.0 * y1 + y2;
    if (den > 0) lag += 0.5 * (y0 - y2) / den;
  }
  const double mean_dt = (win.back().t - win.front().t) / static_cast<double>(n - 1);
  return std::max(0.0, lag) * mean_dt * 1e3;
}

inline ChannelStats computeStats(const std::deque<Sample>& win, Channel Sample::*ch,
                                 bool is_raw, bool has_truth) {
  ChannelStats st;
  const size_t n = win.size();
  if (n < 3) return st;

  double acc2 = 0, vs2 = 0, ws2 = 0;
  for (size_t k = 2; k < n; ++k) {
    const Channel& c0 = win[k - 2].*ch;
    const Channel& c1 = win[k - 1].*ch;
    const Channel& c2 = win[k].*ch;
    const double dt = 0.5 * (win[k].t - win[k - 2].t);
    acc2 += ((c2.p - 2.0 * c1.p + c0.p) / (dt * dt)).squaredNorm();
  }
  for (size_t k = 1; k < n; ++k) {
    const Channel& c1 = win[k - 1].*ch;
    const Channel& c2 = win[k].*ch;
    vs2 += (c2.v - c1.v).squaredNorm();
    ws2 += (c2.w - c1.w).squaredNorm();
  }
  st.pos_acc_rms = std::sqrt(acc2 / static_cast<double>(n - 2));
  st.vel_step_rms = std::sqrt(vs2 / static_cast<double>(n - 1));
  st.angvel_step_rms = std::sqrt(ws2 / static_cast<double>(n - 1));

  if (!is_raw) {
    double pd = 0, ad = 0;
    for (const auto& s : win) {
      pd += ((s.*ch).p - s.raw.p).squaredNorm();
      const double ang = (s.*ch).q.angularDistance(s.raw.q);
      ad += ang * ang;
    }
    st.pos_dev_rms = std::sqrt(pd / static_cast<double>(n));
    st.ang_dev_rms = std::sqrt(ad / static_cast<double>(n));
    st.lag_ms = estimateLagMs(win, ch);
  }

  if (has_truth) {
    double pe = 0, ae = 0, ve = 0, we = 0, pmax = 0;
    for (const auto& s : win) {
      const Channel& c = s.*ch;
      const double e = (c.p - s.truth.p).norm();
      pe += e * e;
      pmax = std::max(pmax, e);
      const double ang = c.q.angularDistance(s.truth.q);
      ae += ang * ang;
      ve += (c.v - s.truth.v).squaredNorm();
      we += (c.w - s.truth.w).squaredNorm();
    }
    const double N = static_cast<double>(n);
    st.pos_rmse = std::sqrt(pe / N);
    st.pos_max = pmax;
    st.ang_rmse = std::sqrt(ae / N);
    st.vel_rmse = std::sqrt(ve / N);
    st.angvel_rmse = std::sqrt(we / N);
  }
  return st;
}

// ----------------------------------------------------------------------------
// Report formatting / CSV
// ----------------------------------------------------------------------------
inline std::string cell(double v, double scale, int prec) {
  char buf[48];
  if (!std::isfinite(v))
    std::snprintf(buf, sizeof buf, "%11s", "n/a");
  else
    std::snprintf(buf, sizeof buf, "%11.*f", prec, v * scale);
  return buf;
}
inline std::string row(const char* label, double raw, double kf, double vb, double scale,
                       int prec) {
  char lab[64];
  std::snprintf(lab, sizeof lab, "%-28s", label);
  return std::string(lab) + cell(raw, scale, prec) + cell(kf, scale, prec) +
         cell(vb, scale, prec) + "\n";
}

inline std::string formatReport(const Report& r, bool synthetic) {
  std::ostringstream o;
  char hdr[160];
  std::snprintf(hdr, sizeof hdr, "filter_eval | %s | window %.1f s, %zu samples, %.1f Hz",
                synthetic ? "SYNTHETIC" : "LIVE MOCAP", r.span_s, r.n, r.rate_hz);
  o << hdr << "\n";
  o << "                                    RAW         KF         VB\n";
  o << row("pos accel RMS [m/s^2]", r.raw.pos_acc_rms, r.kf.pos_acc_rms, r.vb.pos_acc_rms, 1, 2);
  o << row("lin vel step RMS [m/s]", r.raw.vel_step_rms, r.kf.vel_step_rms, r.vb.vel_step_rms, 1, 4);
  o << row("ang vel step RMS [rad/s]", r.raw.angvel_step_rms, r.kf.angvel_step_rms,
           r.vb.angvel_step_rms, 1, 4);
  o << row("pos dev from raw [mm]", r.raw.pos_dev_rms, r.kf.pos_dev_rms, r.vb.pos_dev_rms, 1e3, 3);
  o << row("ang dev from raw [deg]", r.raw.ang_dev_rms, r.kf.ang_dev_rms, r.vb.ang_dev_rms,
           kRad2Deg, 3);
  o << row("lag vs raw [ms]", r.raw.lag_ms, r.kf.lag_ms, r.vb.lag_ms, 1, 1);
  if (r.has_truth) {
    o << "-- vs ground truth --\n";
    o << row("pos RMSE [mm]", r.raw.pos_rmse, r.kf.pos_rmse, r.vb.pos_rmse, 1e3, 3);
    o << row("pos max err [mm]", r.raw.pos_max, r.kf.pos_max, r.vb.pos_max, 1e3, 3);
    o << row("ang RMSE [deg]", r.raw.ang_rmse, r.kf.ang_rmse, r.vb.ang_rmse, kRad2Deg, 3);
    o << row("lin vel RMSE [m/s]", r.raw.vel_rmse, r.kf.vel_rmse, r.vb.vel_rmse, 1, 4);
    o << row("ang vel RMSE [rad/s]", r.raw.angvel_rmse, r.kf.angvel_rmse, r.vb.angvel_rmse, 1, 4);
  }
  o << "-- filter internals --\n";
  o << row("pre-fit |pos innov| [mm]", kNaN, r.innov_kf, r.innov_vb, 1e3, 3);
  o << row("R sigma in use (pos) [mm]", kNaN, r.rsig_kf, r.rsig_vb, 1e3, 3);
  return o.str();
}

inline std::string csvHeader() {
  std::ostringstream o;
  o << "t";
  for (const char* c : {"raw", "kf", "vb", "truth"})
    for (const char* f : {"px", "py", "pz", "qw", "qx", "qy", "qz", "vx", "vy", "vz", "wx", "wy", "wz"})
      o << ',' << c << '_' << f;
  o << ",innov_kf,innov_vb,rsig_kf,rsig_vb,outlier\n";
  return o.str();
}

inline void csvChannel(std::ostringstream& o, const Channel& c, bool valid) {
  auto put = [&](double v) { o << ',' << (valid ? v : kNaN); };
  put(c.p.x()); put(c.p.y()); put(c.p.z());
  put(c.q.w()); put(c.q.x()); put(c.q.y()); put(c.q.z());
  put(c.v.x()); put(c.v.y()); put(c.v.z());
  put(c.w.x()); put(c.w.y()); put(c.w.z());
}

inline std::string csvRow(const Sample& s) {
  std::ostringstream o;
  o.precision(9);
  o << s.t;
  csvChannel(o, s.raw, true);
  csvChannel(o, s.kf, true);
  csvChannel(o, s.vb, true);
  csvChannel(o, s.truth, s.has_truth);
  o << ',' << s.innov_kf << ',' << s.innov_vb << ',' << s.rsig_kf << ',' << s.rsig_vb << ','
    << (s.outlier ? 1 : 0) << '\n';
  return o.str();
}

// ----------------------------------------------------------------------------
// Evaluator: runs KF and VB side by side on the same measurements
// ----------------------------------------------------------------------------
class Evaluator {
 public:
  Evaluator(const FilterParams& fp, double window_s, double max_dt)
      : kf_(fp), vb_(fp), window_s_(window_s), max_dt_(max_dt) {}

  // Returns true (and fills *out) if a sample was produced.
  bool process(double t, const Vector3d& p, Quaterniond q, const Channel* truth, bool outlier,
               Sample* out) {
    q.normalize();
    if (!inited_) {
      start(t, p, q);
      return false;
    }
    const double dt = t - t_prev_;
    if (dt <= 0.0) return false;
    if (dt > max_dt_) {  // dropout: reseed instead of predicting across the gap
      start(t, p, q);
      return false;
    }

    kf_.predict(dt);
    vb_.predict(dt);
    VecZ z;
    z << p, q.w(), q.x(), q.y(), q.z();
    kf_.update(z);
    vb_.update(z);

    Sample s;
    s.t = t;
    s.raw.p = p;
    s.raw.q = q;
    s.raw.v = (p - p_prev_) / dt;
    Quaterniond dq = q_prev_.conjugate() * q;  // body-frame increment
    if (dq.w() < 0) dq.coeffs() *= -1.0;
    const Vector3d vec = dq.vec();
    const double nv = vec.norm();
    s.raw.w = (nv < 1e-12) ? Vector3d(2.0 * vec / dt)
                           : Vector3d(vec / nv * (2.0 * std::atan2(nv, dq.w())) / dt);

    fill(s.kf, kf_);
    fill(s.vb, vb_);
    s.innov_kf = kf_.innovationPosNorm();
    s.innov_vb = vb_.innovationPosNorm();
    s.rsig_kf = kf_.measSigmaPos();
    s.rsig_vb = vb_.measSigmaPos();
    if (truth) {
      s.truth = *truth;
      s.has_truth = true;
    }
    s.outlier = outlier;

    win_.push_back(s);
    while (win_.size() > 2 && win_.back().t - win_.front().t > window_s_) win_.pop_front();

    p_prev_ = p;
    q_prev_ = q;
    t_prev_ = t;
    if (out) *out = s;
    return true;
  }

  Report report() const {
    Report r;
    r.n = win_.size();
    if (r.n < 3) return r;
    r.span_s = win_.back().t - win_.front().t;
    r.rate_hz = r.span_s > 0 ? static_cast<double>(r.n - 1) / r.span_s : 0.0;
    r.has_truth = win_.back().has_truth;
    r.raw = computeStats(win_, &Sample::raw, true, r.has_truth);
    r.kf = computeStats(win_, &Sample::kf, false, r.has_truth);
    r.vb = computeStats(win_, &Sample::vb, false, r.has_truth);
    double ik = 0, iv = 0, rk = 0, rv = 0;
    for (const auto& s : win_) {
      ik += s.innov_kf; iv += s.innov_vb; rk += s.rsig_kf; rv += s.rsig_vb;
    }
    const double N = static_cast<double>(r.n);
    r.innov_kf = ik / N; r.innov_vb = iv / N; r.rsig_kf = rk / N; r.rsig_vb = rv / N;
    return r;
  }

  void resetWindow() { win_.clear(); }

 private:
  static void fill(Channel& c, const PoseFilter& f) {
    c.p = f.position();
    c.q = f.orientation();
    c.v = f.linearVelocity();
    c.w = f.angularVelocity();
  }
  void start(double t, const Vector3d& p, const Quaterniond& q) {
    kf_.initialise(p, q);
    vb_.initialise(p, q);
    p_prev_ = p;
    q_prev_ = q;
    t_prev_ = t;
    inited_ = true;
    win_.clear();
  }

  StandardKF kf_;
  IAEKFVB vb_;
  double window_s_, max_dt_;
  bool inited_ = false;
  double t_prev_ = 0.0;
  Vector3d p_prev_ = Vector3d::Zero();
  Quaterniond q_prev_ = Quaterniond::Identity();
  std::deque<Sample> win_;
};

// ----------------------------------------------------------------------------
// Synthetic source: smooth known trajectory + Gaussian noise + outliers + optional
// step increase in noise level (to exercise the VB filter's noise adaptation).
// ----------------------------------------------------------------------------
struct SynthParams {
  double rate_hz = 120.0;
  double sigma_pos = 1e-3;     // m
  double sigma_ang = 2e-3;     // rad
  double outlier_prob = 0.01;  // per sample
  double outlier_pos = 0.05;   // m
  double outlier_ang = 0.30;   // rad
  double noise_jump_time = 0.0;  // s; <= 0 disables
  double noise_jump_gain = 5.0;  // noise multiplier after the jump
  unsigned seed = 42;
  Vector3d center = Vector3d(0.4, 0.0, 0.4);
};

class SyntheticSource {
 public:
  struct Frame {
    double t;
    Vector3d p;
    Quaterniond q;
    Channel truth;
    bool outlier;
  };

  explicit SyntheticSource(const SynthParams& sp) : sp_(sp), rng_(sp.seed) {}

  Frame next() {
    const double dt = 1.0 / sp_.rate_hz;
    Frame f;
    f.t = t_;
    f.truth.p = sp_.center + Vector3d(0.15 * std::sin(0.7 * t_), 0.10 * std::sin(1.1 * t_ + 0.5),
                                      0.05 * std::sin(1.7 * t_));
    f.truth.v = Vector3d(0.15 * 0.7 * std::cos(0.7 * t_), 0.10 * 1.1 * std::cos(1.1 * t_ + 0.5),
                         0.05 * 1.7 * std::cos(1.7 * t_));
    f.truth.w = bodyRate(t_);
    f.truth.q = q_;

    const double gain =
        (sp_.noise_jump_time > 0.0 && t_ >= sp_.noise_jump_time) ? sp_.noise_jump_gain : 1.0;
    f.p = f.truth.p + gain * sp_.sigma_pos * randn3();
    f.q = f.truth.q * expMap(gain * sp_.sigma_ang * randn3());
    f.outlier = (ud_(rng_) < sp_.outlier_prob);
    if (f.outlier) {
      f.p += sp_.outlier_pos * randn3().normalized();
      f.q = f.q * expMap(sp_.outlier_ang * randn3().normalized());
    }
    f.q.normalize();

    q_ = (q_ * expMap(bodyRate(t_ + 0.5 * dt) * dt)).normalized();  // advance truth
    t_ += dt;
    return f;
  }

 private:
  static Vector3d bodyRate(double t) {
    return Vector3d(0.6 * std::sin(0.5 * t), 0.4 * std::cos(0.8 * t), 0.5 * std::sin(0.3 * t + 1.0));
  }
  static Quaterniond expMap(const Vector3d& r) {
    const double a = r.norm();
    if (a < 1e-12) return Quaterniond(1.0, 0.5 * r.x(), 0.5 * r.y(), 0.5 * r.z()).normalized();
    return Quaterniond(Eigen::AngleAxisd(a, r / a));
  }
  Vector3d randn3() { return Vector3d(nd_(rng_), nd_(rng_), nd_(rng_)); }

  SynthParams sp_;
  std::mt19937 rng_;
  std::normal_distribution<double> nd_{0.0, 1.0};
  std::uniform_real_distribution<double> ud_{0.0, 1.0};
  double t_ = 0.0;
  Quaterniond q_ = Quaterniond::Identity();
};

}  // namespace fe