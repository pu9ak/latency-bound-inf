// The robot's CPU work (robot.cpp runs it). Each task is a team of threads that share one job.
//
//   costmap   LiDAR obstacle map as in ROS 2 Nav2: clear along each laser ray, mark hits, inflate
//             obstacles with a distance transform, combine the layers. The map covers the
//             LiDAR's range at Nav2's default 5 cm.
//   kdnn      LiDAR scan alignment: for each point of a scan its 5 nearest neighbours in a map of
//             earlier scans (KD-tree), then one alignment step; a fixed number of iterations.
//   sgm       stereo depth: OpenCV's semi-global matching on a rectified pair, one strip per
//             thread with an overlap, as OpenCV's own parallel version does.
//   cameras   four raw 640x480 colour cameras: copy each frame and shrink it, keeping its shape,
//             to the size the policy takes. The newest pictures are left in shared memory.
//   tracking  a Panda arm follows a target: colour and depth picture (rendered before the run),
//             colour mask, target position, inverse kinematics, 50 ms of physics (MuJoCo).
#pragma once
#include <mujoco/mujoco.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <algorithm>
#include <barrier>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

#include "meter.h"

typedef std::map<std::string, std::string> Options;

template <typename T>
static std::vector<T> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) DIE("cannot read %s", path.c_str());
  std::vector<T> data(f.tellg() / sizeof(T));
  f.seekg(0);
  f.read((char*)data.data(), data.size() * sizeof(T));
  return data;
}

struct Task {
  int n = 1;  // threads
  std::unique_ptr<std::barrier<>> sync;
  virtual ~Task() = default;
  void meet() { sync->arrive_and_wait(); }
  virtual void load(const Options&) = 0;
  virtual void work(int worker, long job) = 0;  // called by every thread of the team
  virtual double result() { return 0; }         // for a check that the work is real
  std::pair<size_t, size_t> part(size_t size, int worker) const {
    return {size * worker / n, size * (worker + 1) / n};
  }
};

struct Point {
  float x, y, z, i;
};

struct Scans {  // scans.bin: points of all scans; scans.txt: how many each has
  std::vector<Point> points;
  std::vector<size_t> begin{0};
  void load(const std::string& folder) {
    points = read_file<Point>(folder + "/scans.bin");
    std::ifstream f(folder + "/scans.txt");
    for (size_t k; f >> k;) begin.push_back(begin.back() + k);
    if (begin.size() < 3 || begin.back() != points.size()) DIE("scans.txt does not fit scans.bin");
  }
  size_t count() const { return begin.size() - 1; }
};

// --- costmap ---

struct Costmap : Task {
  static constexpr float CELL = 0.05f, FAR = 1e4f;
  static constexpr int BLOCK = 128;
  static constexpr int REACH = 11;  // Nav2's default inflation radius, 0.55 m
  static constexpr uint8_t LETHAL = 254;
  int side = 0;
  Scans scans;
  std::vector<uint8_t> fixed, obstacles, master;
  std::vector<uint32_t> voxels;  // one bit per 20 cm of height, as Nav2's voxel layer
  std::vector<float> distance;
  uint8_t cost[REACH * REACH + 1];
  long lethal = 0;

  void load(const Options& o) override {
    side = 2 * (int)(atof(o.at("costmap-range-m").c_str()) / CELL);
    scans.load(o.at("inputs"));
    const size_t cells = (size_t)side * side;
    fixed.assign(cells, 0);
    obstacles.assign(cells, 0);
    master.assign(cells, 0);
    voxels.assign(cells, 0);
    distance.assign(cells, FAR);
    for (int d2 = 0; d2 <= REACH * REACH; d2++)  // Nav2: exp(-3 (d - robot radius)) * 253
      cost[d2] = d2 == 0 ? LETHAL : (uint8_t)std::min(253.0, 253 * exp(-3 * std::max(0.0, sqrt(d2) * CELL - 0.22)));
  }

  void ray(int x1, int y1, uint32_t bits) {  // free from the robot to the hit
    int x = side / 2, y = side / 2;
    const int dx = abs(x1 - x), dy = -abs(y1 - y), sx = x < x1 ? 1 : -1, sy = y < y1 ? 1 : -1;
    for (int error = dx + dy; x != x1 || y != y1;) {
      uint32_t* v = &voxels[(size_t)y * side + x];
      __atomic_store_n(v, __atomic_load_n(v, __ATOMIC_RELAXED) & ~bits, __ATOMIC_RELAXED);
      const int twice = 2 * error;
      if (twice >= dy) error += dy, x += sx;
      if (twice <= dx) error += dx, y += sy;
    }
  }

  void work(int w, long job) override {
    const size_t scan = job % scans.count(), first = scans.begin[scan];
    const auto [p0, p1] = part(scans.begin[scan + 1] - first, w);
    const auto cell = [&](float v) { return (int)(v / CELL) + side / 2; };
    for (int marking = 0; marking < 2; marking++) {
      for (size_t k = p0; k < p1; k++) {
        const Point& p = scans.points[first + k];
        const int x = cell(p.x), y = cell(p.y), level = (int)((p.z + 1.73f) / 0.2f);
        if (x < 0 || y < 0 || x >= side || y >= side || level < 0 || level > 15) continue;
        if (!marking) ray(x, y, 1u << level);
        else if (level > 0) __atomic_fetch_or(&voxels[(size_t)y * side + x], 1u << level, __ATOMIC_RELAXED);
      }
      meet();
    }
    const auto [y0, y1] = part(side, w);
    long hits = 0;
    for (size_t i = y0 * side; i < y1 * side; i++) {
      obstacles[i] = voxels[i] ? LETHAL : 0;
      hits += voxels[i] != 0;
    }
    __atomic_fetch_add(&lethal, hits, __ATOMIC_RELAXED);
    meet();
    // Distance to the nearest obstacle in the same column: down, then up.
    const auto [x0, x1] = part(side, w);
    for (int y = 0; y < side; y++) {
      const uint8_t* hit = &obstacles[(size_t)y * side];
      float* d = &distance[(size_t)y * side];
      const float* above = y ? d - side : nullptr;
      for (size_t x = x0; x < x1; x++) d[x] = hit[x] ? 0 : above ? above[x] + 1 : FAR;
    }
    for (int y = side - 2; y >= 0; y--) {
      float* d = &distance[(size_t)y * side];
      const float* below = d + side;
      for (size_t x = x0; x < x1; x++) d[x] = std::min(d[x], below[x] + 1);
    }
    meet();
    // Then across, and the layers together.
    std::vector<float>& squared = scratch[w];
    squared.resize(side);
    for (size_t y = y0; y < y1; y++) {
      const float* d = &distance[y * side];
      const uint8_t *a = &fixed[y * side], *b = &obstacles[y * side];
      uint8_t* out = &master[y * side];
      for (int x = 0; x < side; x++) out[x] = std::max(a[x], b[x]);
      for (int block = 0; block < side; block += BLOCK) {  // most of the map is far from anything
        const int start = std::max(0, block - REACH), end = std::min(side, block + BLOCK + REACH);
        float nearest = FAR;
        for (int x = start; x < end; x++) nearest = std::min(nearest, d[x]);
        if (nearest > REACH) continue;
        std::fill_n(&squared[block], std::min(BLOCK, side - block), FAR);
        for (int k = -REACH; k <= REACH; k++) {
          const float add = k * k;
          const int from = std::max(block, -k), to = std::min({block + BLOCK, side, side - k});
          for (int x = from; x < to; x++) squared[x] = std::min(squared[x], d[x + k] * d[x + k] + add);
        }
        for (int x = block; x < std::min(side, block + BLOCK); x++)
          if (squared[x] <= REACH * REACH) out[x] = std::max(out[x], cost[(int)squared[x]]);
      }
    }
  }
  std::vector<float> scratch[16];
  double result() override { const double v = lethal; lethal = 0; return v; }
};

// --- nearest neighbours ---

struct Kdnn : Task {
  static constexpr int K = 5, LEAF = 16;
  struct Node {
    float split;
    int axis;  // -1: leaf
  };
  Scans scans;
  std::vector<Point> map;
  std::vector<Node> nodes;
  int iterations = 0;
  std::vector<std::vector<size_t>> chosen;  // per scan: the points left after thinning
  double shift[3];
  struct Sum {
    double d[3] = {}, error = 0;
    long n = 0;
    char pad[24];
  } sums[16];
  double mean_error = 0;

  void build(size_t node, size_t from, size_t to) {
    if (node >= nodes.size()) nodes.resize(2 * node + 2, {0, -1});
    if (to - from <= LEAF) {
      nodes[node] = {0, -1};
      return;
    }
    float low[3] = {1e9, 1e9, 1e9}, high[3] = {-1e9, -1e9, -1e9};
    for (size_t k = from; k < to; k++)
      for (int a = 0; a < 3; a++) {
        const float v = (&map[k].x)[a];
        low[a] = std::min(low[a], v);
        high[a] = std::max(high[a], v);
      }
    int axis = 0;
    for (int a = 1; a < 3; a++)
      if (high[a] - low[a] > high[axis] - low[axis]) axis = a;
    const size_t middle = (from + to) / 2;
    std::nth_element(map.begin() + from, map.begin() + middle, map.begin() + to,
                     [axis](const Point& a, const Point& b) { return (&a.x)[axis] < (&b.x)[axis]; });
    nodes[node] = {(&map[middle].x)[axis], axis};
    build(2 * node + 1, from, middle);
    build(2 * node + 2, middle, to);
  }

  struct Best {
    float d[K];
    size_t at[K];
  };
  void search(size_t node, size_t from, size_t to, const float* q, Best& best) const {
    const Node& here = nodes[node];
    if (here.axis < 0) {
      for (size_t k = from; k < to; k++) {
        const float x = map[k].x - q[0], y = map[k].y - q[1], z = map[k].z - q[2];
        const float d = x * x + y * y + z * z;
        if (d >= best.d[K - 1]) continue;
        int i = K - 1;
        for (; i > 0 && best.d[i - 1] > d; i--) best.d[i] = best.d[i - 1], best.at[i] = best.at[i - 1];
        best.d[i] = d;
        best.at[i] = k;
      }
      return;
    }
    const size_t middle = (from + to) / 2;
    const float gap = q[here.axis] - here.split;
    const bool left = gap < 0;
    if (left) search(2 * node + 1, from, middle, q, best);
    else search(2 * node + 2, middle, to, q, best);
    if (gap * gap < best.d[K - 1]) {
      if (left) search(2 * node + 2, middle, to, q, best);
      else search(2 * node + 1, from, middle, q, best);
    }
  }

  // Scans are already in one frame (setup/robot_inputs.py uses the car's recorded positions).
  // The map is every other scan; the scans between are the ones to align.
  void load(const Options& o) override {
    scans.load(o.at("inputs") + "/aligned");
    iterations = atoi(o.at("kdnn-iterations").c_str());
    const size_t every = atoi(o.at("kdnn-every").c_str());
    for (size_t s = 0; s < scans.count(); s++) {
      if (s % 2 == 0) {
        map.insert(map.end(), scans.points.begin() + scans.begin[s], scans.points.begin() + scans.begin[s + 1]);
      } else {
        chosen.emplace_back();
        for (size_t k = scans.begin[s]; k < scans.begin[s + 1]; k += every) chosen.back().push_back(k);
      }
    }
    build(0, 0, map.size());
  }

  void work(int w, long job) override {
    const std::vector<size_t>& mine = chosen[job % chosen.size()];
    const auto [from, to] = part(mine.size(), w);
    if (w == 0) shift[0] = 0.10, shift[1] = -0.05, shift[2] = 0.02;  // the guess is a bit off
    meet();
    for (int round = 0; round < iterations; round++) {
      Sum sum;
      for (size_t k = from; k < to; k++) {
        const Point& p = scans.points[mine[k]];
        const float q[3] = {p.x + (float)shift[0], p.y + (float)shift[1], p.z + (float)shift[2]};
        Best best;
        std::fill(best.d, best.d + K, 1.0f);  // within 1 m
        std::fill(best.at, best.at + K, SIZE_MAX);
        search(0, 0, map.size(), q, best);
        if (best.at[K - 1] == SIZE_MAX) continue;
        for (int a = 0; a < 3; a++) {
          float centre = 0;
          for (int i = 0; i < K; i++) centre += (&map[best.at[i]].x)[a];
          sum.d[a] += centre / K - q[a];
        }
        sum.error += sqrtf(best.d[0]);
        sum.n++;
      }
      sums[w] = sum;
      meet();
      if (w == 0) {
        Sum all;
        for (int t = 0; t < n; t++) {
          for (int a = 0; a < 3; a++) all.d[a] += sums[t].d[a];
          all.error += sums[t].error;
          all.n += sums[t].n;
        }
        for (int a = 0; a < 3 && all.n; a++) shift[a] += all.d[a] / all.n;
        mean_error = all.n ? all.error / all.n : NAN;
      }
      meet();
    }
  }
  double result() override { return mean_error * 1e3; }  // mm to the nearest map point
};

// --- stereo depth ---

struct Sgm : Task {
  int width = 0, height = 0, disparities = 0, mode = 0;
  std::vector<uint8_t> left, right;
  std::vector<cv::Ptr<cv::StereoSGBM>> matcher;
  std::vector<cv::Mat> strips;
  cv::Mat disparity;
  size_t pictures = 0;
  static constexpr int OVERLAP = 16;

  void load(const Options& o) override {
    const std::string folder = o.at("inputs");
    std::ifstream f(folder + "/stereo.txt");
    if (!(f >> width >> height)) DIE("cannot read stereo.txt");
    left = read_file<uint8_t>(folder + "/left.gray");
    right = read_file<uint8_t>(folder + "/right.gray");
    pictures = left.size() / ((size_t)width * height);
    const int scale = atoi(o.at("sgm-scale").c_str());
    if (scale > 1) {
      const int w = width / scale, h = height / scale;
      for (auto* side : {&left, &right}) {
        std::vector<uint8_t> small(pictures * w * h);
        for (size_t p = 0; p < pictures; p++) {
          cv::Mat out(h, w, CV_8U, &small[p * w * h]);
          cv::resize(cv::Mat(height, width, CV_8U, &(*side)[p * width * height]), out, out.size(), 0, 0,
                     cv::INTER_AREA);
        }
        *side = std::move(small);
      }
      width = w;
      height = h;
    }
    disparities = atoi(o.at("sgm-disparities").c_str());
    mode = o.at("sgm-mode") == "full" ? cv::StereoSGBM::MODE_HH : cv::StereoSGBM::MODE_SGBM;
    strips.resize(n);
    disparity.create(height, width, CV_16S);
    for (int w = 0; w < n; w++)  // OpenCV's sample settings: block 5, P1 = 8 b^2, P2 = 32 b^2
      matcher.push_back(cv::StereoSGBM::create(0, disparities, 5, 200, 800, 1, 63, 10, 100, 32, mode));
  }
  void work(int w, long job) override {
    const size_t at = (job % pictures) * width * height;
    const cv::Mat a(height, width, CV_8U, &left[at]), b(height, width, CV_8U, &right[at]);
    const auto [y0, y1] = part(height, w);
    const int from = std::max(0, (int)y0 - OVERLAP), to = std::min(height, (int)y1 + OVERLAP);
    matcher[w]->compute(a.rowRange(from, to), b.rowRange(from, to), strips[w]);
    strips[w].rowRange(y0 - from, y1 - from).copyTo(disparity.rowRange(y0, y1));
  }
  double result() override { return 100.0 * cv::countNonZero(disparity > 0) / disparity.total(); }
};

// --- the robot's cameras ---

// harness/workers/protocol.py reads it. Picture number N is in slot N % 2, so the newest one stays
// whole while the next is written, and the model never waits for the cameras.
struct SharedPictures {
  static constexpr int VIEWS = 4, SIDE = 256;
  uint64_t sequence;
  uint8_t pixels[2][VIEWS][SIDE][SIDE][3];
};

struct Cameras : Task {
  static constexpr int W = 640, H = 480;
  static constexpr size_t BYTES = W * H * 3;
  std::vector<uint8_t> clips[SharedPictures::VIEWS];
  std::vector<uint8_t> arrived;
  SharedPictures* shared = nullptr;
  std::string path;

  void load(const Options& o) override {
    const char* names[] = {"cam_high", "cam_left_wrist", "cam_right_wrist", "cam_low"};
    for (int c = 0; c < SharedPictures::VIEWS; c++)
      clips[c] = read_file<uint8_t>(o.at("inputs") + "/" + names[c] + ".rgb");
    arrived.resize(BYTES * SharedPictures::VIEWS);
    path = o.at("pictures");
    const std::string part = path + ".part";
    const int fd = open(part.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, sizeof(SharedPictures))) DIE("cannot make %s", path.c_str());
    shared = (SharedPictures*)mmap(nullptr, sizeof(SharedPictures), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (shared == MAP_FAILED) DIE("cannot map %s", path.c_str());
    close(fd);
    work(0, 0);
    if (rename(part.c_str(), path.c_str())) DIE("cannot make %s", path.c_str());
  }
  ~Cameras() override { unlink(path.c_str()); }

  void work(int, long job) override {
    const uint64_t number = shared->sequence + 1;
    for (int c = 0; c < SharedPictures::VIEWS; c++) {
      uint8_t* frame = &arrived[c * BYTES];
      memcpy(frame, &clips[c][job % (clips[c].size() / BYTES) * BYTES], BYTES);
      constexpr int S = SharedPictures::SIDE, HIGH = S * H / W, TOP = (S - HIGH) / 2;
      const cv::Mat in(H, W, CV_8UC3, frame);
      cv::Mat out(S, S, CV_8UC3, shared->pixels[number % 2][c]);
      out.setTo(0);
      cv::Mat inside = out.rowRange(TOP, TOP + HIGH);
      cv::resize(in, inside, inside.size(), 0, 0, cv::INTER_AREA);
    }
    __atomic_store_n(&shared->sequence, number, __ATOMIC_RELEASE);
  }
  double result() override { return shared->sequence; }
};

// --- arm tracking ---

struct Tracking : Task {
  static constexpr int SIDE = 656;
  static constexpr double PERIOD_S = 0.05;
  mjModel* model = nullptr;
  mjData *arm = nullptr, *plan = nullptr;
  std::vector<uint8_t> color;
  std::vector<float> depth;
  std::vector<uint8_t> color_now;
  std::vector<float> depth_now;
  cv::Mat hsv, low, high, mask, labels, stats, centres;
  int hand = -1, camera = -1, target = -1, joints[7], motors[7];
  double error_mm = 0;

  void load(const Options& o) override {
    const std::string folder = o.at("inputs") + "/tracking";
    char why[500];
    model = mj_loadXML((folder + "/scene.xml").c_str(), nullptr, why, sizeof why);
    if (!model) DIE("MuJoCo: %s", why);
    arm = mj_makeData(model);
    plan = mj_makeData(model);
    mj_resetDataKeyframe(model, arm, 0);
    mj_forward(model, arm);
    hand = mj_name2id(model, mjOBJ_SITE, "grip");
    camera = mj_name2id(model, mjOBJ_CAMERA, "watch");
    target = mj_name2id(model, mjOBJ_BODY, "target");
    if (hand < 0 || camera < 0 || target < 0) DIE("scene.xml has no grip, watch or target");
    for (int j = 0; j < 7; j++) {
      joints[j] = mj_name2id(model, mjOBJ_JOINT, ("joint" + std::to_string(j + 1)).c_str());
      motors[j] = mj_name2id(model, mjOBJ_ACTUATOR, ("actuator" + std::to_string(j + 1)).c_str());
    }
    color = read_file<uint8_t>(folder + "/color.rgb");
    depth = read_file<float>(folder + "/depth.f32");
    if (color.size() / 3 != depth.size() || depth.size() % (SIDE * SIDE)) DIE("unexpected pictures");
    color_now.resize(SIDE * SIDE * 3);
    depth_now.resize(SIDE * SIDE);
  }

  void work(int, long job) override {
    const size_t frames = depth.size() / (SIDE * SIDE), at = job % frames * SIDE * SIDE;
    memcpy(color_now.data(), &color[at * 3], color_now.size());
    memcpy(depth_now.data(), &depth[at], depth_now.size() * 4);
    // Where is the red target in the picture?
    const cv::Mat rgb(SIDE, SIDE, CV_8UC3, color_now.data()), range(SIDE, SIDE, CV_32F, depth_now.data());
    cv::cvtColor(rgb, hsv, cv::COLOR_RGB2HSV);
    cv::inRange(hsv, cv::Scalar(0, 150, 60), cv::Scalar(8, 255, 255), low);
    cv::inRange(hsv, cv::Scalar(172, 150, 60), cv::Scalar(180, 255, 255), high);
    cv::bitwise_or(low, high, mask);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
    const int found = cv::connectedComponentsWithStats(mask, labels, stats, centres);
    int best = 0;
    for (int k = 1; k < found; k++)
      if (!best || stats.at<int>(k, cv::CC_STAT_AREA) > stats.at<int>(best, cv::CC_STAT_AREA)) best = k;
    if (best) {
      const double u = centres.at<double>(best, 0), v = centres.at<double>(best, 1);
      const double z = cv::mean(range, labels == best)[0];
      const double focal = 0.5 * SIDE / tan(model->cam_fovy[camera] * M_PI / 360);
      const double seen[3] = {(u - (SIDE - 1) / 2.0) * z / focal, -(v - (SIDE - 1) / 2.0) * z / focal, -z};
      double goal[3];
      mju_mulMatVec3(goal, arm->cam_xmat + 9 * camera, seen);
      mju_addTo3(goal, arm->cam_xpos + 3 * camera);
      goal[2] += 0.10;  // stay 10 cm above it
      follow(goal);
    }
    for (int k = 0, steps = (int)lround(PERIOD_S / model->opt.timestep); k < steps; k++) mj_step(model, arm);
  }

  void follow(const double goal[3]) {  // damped least squares on the seven joints
    mju_copy(plan->qpos, arm->qpos, model->nq);
    std::vector<double> jacobian(3 * model->nv);
    double error[3] = {};
    for (int round = 0; round < 10; round++) {
      mj_kinematics(model, plan);
      mj_comPos(model, plan);
      mju_sub3(error, goal, plan->site_xpos + 3 * hand);
      if (mju_norm3(error) < 1e-4) break;
      mj_jacSite(model, plan, jacobian.data(), nullptr, hand);
      cv::Matx<double, 3, 7> J;
      for (int r = 0; r < 3; r++)
        for (int j = 0; j < 7; j++) J(r, j) = jacobian[r * model->nv + model->jnt_dofadr[joints[j]]];
      const cv::Matx<double, 3, 3> damped = J * J.t() + 1e-4 * cv::Matx<double, 3, 3>::eye();
      const cv::Matx<double, 7, 1> step = J.t() * damped.inv() * cv::Matx<double, 3, 1>(error);
      for (int j = 0; j < 7; j++) plan->qpos[model->jnt_qposadr[joints[j]]] += step(j);
    }
    for (int j = 0; j < 7; j++) arm->ctrl[motors[j]] = plan->qpos[model->jnt_qposadr[joints[j]]];
    double gap[3];
    mju_sub3(gap, goal, arm->site_xpos + 3 * hand);
    error_mm = 1e3 * mju_norm3(gap);
  }
  double result() override { return error_mm; }  // hand to its goal; a few cm behind a moving target
};
