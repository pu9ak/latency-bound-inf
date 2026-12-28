// N cameras on the CPU: what runs next to the model (harness.sensor).
//
//   cameras --clip FILE --streams N --cpus 0,1,... --hz 30 --mode decoded|hardware|software|arithmetic
//           --out frames.csv --ready ready.json [--cpu-ms X] [--cap-mbps X]
//
// Every 1/hz s all cameras release one 1080p frame (an epoch). One thread per listed CPU,
// pinned to it, serves the streams assigned to it in turn. For each frame it
//   decoded:    copies a picture that was decoded before the run, as if a hardware decoder had
//               just written it, converts it to BGR and then to gray, and computes motion
//               statistics against the previous one with OpenCV. Each stream has its own
//               PICTURES pictures (2 s) and repeats them;
//   hardware:   the same work on pictures that Thor's decoder delivers during the run. The
//               decoder also runs a GPU kernel per picture (ConvertNV12BLtoNV12, about 50 us),
//               outside any MPS partition: that is why "decoded" exists. It works one or two
//               pictures ahead, so decoding time is not in the latency;
//   software:   decodes H.264 on this thread and computes motion statistics against the previous
//               frame (absolute luma difference, threshold, active pixels in each quadrant);
//   arithmetic: spins on multiply-adds in registers for --cpu-ms of CPU time. The same cores and
//               CPU time with almost no memory traffic: the control for "the cameras are busy".
// A frame whose successor has already been released when its turn comes is dropped (depth-1
// mailbox, as in harness.mailbox).
//
// The clip's packets are read once and each stream gets its own copy, as separate cameras would
// deliver separate buffers. Streams start at different points of the clip; their
// keyframes fall in different epochs, as unsynchronised encoders' do. Software mode loops the clip;
// hardware mode does not, and stops with an error if the clip is too short for the run.
//
// --cap-mbps limits the memory traffic of all threads together, split evenly between them. Each
// thread counts its own L2 refills and write-backs (64 bytes each) with a hardware counter that
// interrupts it every STEP_US worth of its share; the handler then sleeps until the thread's
// average since it was last idle is back under its share. 0 (the default) means no cap; the
// counters run either way, so the two arms differ only in the sleeping. The counters do not see
// GStreamer's threads, so in hardware mode the pictures' way into CPU memory is not capped.
//
// Rows go to memory and are written at exit (SIGTERM or SIGINT), so the run does no file I/O:
//   stream,epoch,t_release,t_start,t_done,cpu_ms,bytes,throttled_ms,outcome,active
// Times are CLOCK_MONOTONIC seconds; bytes is this thread's own L2 traffic during the frame.
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <opencv2/imgproc.hpp>
#include <string>
#include <thread>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/log.h>
}

#include "meter.h"

static const int PICTURES = 60, WIDTH = 1920, HEIGHT = 1080;
static const int THRESHOLD = 15;  // luma change that counts as motion

// --- one camera ---

struct Camera {
  virtual ~Camera() = default;
  virtual bool decode() = 0;        // take the next picture; false if there is none
  virtual void skip() = 0;          // drop the next picture
  virtual long motion() = 0;        // pixels that changed since the previous picture
};

// What an ordinary OpenCV program does with each NV12 picture that a decoder gives it.
struct OpencvCamera : Camera {
  cv::Mat bgr, gray, previous, difference, moved;

  void convert(uint8_t* nv12) {
    const cv::Mat luma(HEIGHT, WIDTH, CV_8UC1, nv12);
    const cv::Mat chroma(HEIGHT / 2, WIDTH / 2, CV_8UC2, nv12 + WIDTH * HEIGHT);
    cv::cvtColorTwoPlane(luma, chroma, bgr, cv::COLOR_YUV2BGR_NV12);
    cv::swap(gray, previous);
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  }

  long motion() override {
    if (previous.empty()) return 0;
    cv::absdiff(gray, previous, difference);
    cv::threshold(difference, moved, THRESHOLD, 255, cv::THRESH_BINARY);
    long active = 0;
    for (int q = 0; q < 4; q++)
      active += cv::countNonZero(
          moved(cv::Rect(q % 2 * WIDTH / 2, q / 2 * HEIGHT / 2, WIDTH / 2, HEIGHT / 2)));
    return active;
  }
};

struct HardwareCamera : OpencvCamera {
  GstElement *pipeline = nullptr, *sink = nullptr;

  explicit HardwareCamera(const std::string& clip) {
    const std::string text =
        "filesrc location=" + clip + " ! qtdemux ! h264parse ! nvv4l2decoder ! nvvidconv ! "
        "video/x-raw,format=NV12,width=1920,height=1080 ! "
        "appsink name=sink sync=false max-buffers=1 drop=false";
    GError* error = nullptr;
    pipeline = gst_parse_launch(text.c_str(), &error);
    if (error) DIE("%s", error->message);
    sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
    gst_element_set_state(pipeline, GST_STATE_PLAYING);
  }

  GstSample* pull() {
    GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 5 * GST_SECOND);
    if (!sample) DIE("no picture from the decoder: the clip ended, or decoding failed");
    return sample;
  }
  void skip() override { gst_sample_unref(pull()); }

  bool decode() override {
    GstSample* sample = pull();
    GstBuffer* buffer = gst_sample_get_buffer(sample);
    GstMapInfo map;
    if (!gst_buffer_map(buffer, &map, GST_MAP_READ)) DIE("cannot read a picture");
    if (map.size != WIDTH * HEIGHT * 3 / 2) DIE("unexpected picture size %zu", map.size);
    convert(map.data);
    gst_buffer_unmap(buffer, &map);
    gst_sample_unref(sample);
    return true;
  }
};

struct Clip {
  AVCodecParameters* parameters = nullptr;
  std::vector<AVPacket*> packets;
  std::vector<size_t> keyframes;
};

static Clip read_clip(const char* path) {
  Clip clip;
  AVFormatContext* format = nullptr;
  if (avformat_open_input(&format, path, nullptr, nullptr) < 0) DIE("cannot open %s", path);
  if (avformat_find_stream_info(format, nullptr) < 0) DIE("cannot read %s", path);
  const int video = av_find_best_stream(format, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
  if (video < 0) DIE("no video in %s", path);
  clip.parameters = avcodec_parameters_alloc();
  avcodec_parameters_copy(clip.parameters, format->streams[video]->codecpar);
  AVPacket* packet = av_packet_alloc();
  while (av_read_frame(format, packet) >= 0) {
    if (packet->stream_index == video) {
      if (packet->flags & AV_PKT_FLAG_KEY) clip.keyframes.push_back(clip.packets.size());
      clip.packets.push_back(av_packet_clone(packet));
    }
    av_packet_unref(packet);
  }
  avformat_close_input(&format);
  if (clip.keyframes.empty() || clip.keyframes[0] != 0) DIE("clip does not start at a keyframe");
  return clip;
}

struct SoftwareCamera : Camera {
  int id = 0;
  std::vector<AVPacket*> packets;  // this camera's own copy
  size_t next = 0;
  AVCodecContext* decoder = nullptr;
  AVFrame *current = av_frame_alloc(), *previous = av_frame_alloc();

  SoftwareCamera(int id, const Clip& clip) : id(id) {
    for (AVPacket* p : clip.packets) {
      AVPacket* copy = av_packet_alloc();
      if (av_new_packet(copy, p->size) < 0) DIE("out of memory");
      memcpy(copy->data, p->data, p->size);
      av_packet_copy_props(copy, p);
      packets.push_back(copy);
    }
    next = clip.keyframes[(id + id / clip.keyframes.size()) % clip.keyframes.size()];
    const AVCodec* codec = avcodec_find_decoder(clip.parameters->codec_id);
    if (!codec) DIE("no software decoder for the clip");
    decoder = avcodec_alloc_context3(codec);
    avcodec_parameters_to_context(decoder, clip.parameters);
    decoder->thread_count = 1;
    decoder->flags |= AV_CODEC_FLAG_LOW_DELAY;
    if (avcodec_open2(decoder, codec, nullptr) < 0) DIE("cannot open the decoder");
  }

  ~SoftwareCamera() override {
    for (AVPacket* p : packets) av_packet_free(&p);
    avcodec_free_context(&decoder);
    av_frame_free(&current);
    av_frame_free(&previous);
  }

  // Decode the next packet. False if it gave no picture (the first after a start or loop).
  bool decode() override {
    if (next == packets.size()) {
      next = 0;
      avcodec_flush_buffers(decoder);
    }
    if (avcodec_send_packet(decoder, packets[next++]) < 0) return false;
    std::swap(current, previous);
    if (avcodec_receive_frame(decoder, current) < 0) {
      std::swap(current, previous);
      return false;
    }
    return true;
  }

  void skip() override {
    if (++next > packets.size()) next = 1;
  }

  // Pixels that changed by more than THRESHOLD, summed over the four quadrants.
  long motion() override {
    if (!previous->data[0] || previous->width != current->width) return 0;
    const int w = current->width / 2, h = current->height / 2;
    long active = 0;
    for (int q = 0; q < 4; q++) {
      long in_quadrant = 0;
      for (int y = (q / 2) * h; y < (q / 2 + 1) * h; y++) {
        const uint8_t* a = current->data[0] + (size_t)y * current->linesize[0] + (q % 2) * w;
        const uint8_t* b = previous->data[0] + (size_t)y * previous->linesize[0] + (q % 2) * w;
        int row = 0;
        for (int x = 0; x < w; x++) row += (a[x] > b[x] ? a[x] - b[x] : b[x] - a[x]) > THRESHOLD;
        in_quadrant += row;
      }
      active += in_quadrant;
    }
    return active;
  }
};

// Plays pictures that a SoftwareCamera decoded before the run.
struct DecodedCamera : OpencvCamera {
  std::vector<std::vector<uint8_t>> pictures;
  std::vector<uint8_t> arrived = std::vector<uint8_t>(WIDTH * HEIGHT * 3 / 2);
  size_t next = 0;

  DecodedCamera(int id, const Clip& clip) {
    SoftwareCamera source(id, clip);
    for (int tries = 0; pictures.size() < (size_t)PICTURES; tries++) {
      if (tries > 2 * PICTURES) DIE("cannot decode the clip");
      if (!source.decode()) continue;
      const AVFrame* f = source.current;
      if (f->width != WIDTH || f->height != HEIGHT ||
          (f->format != AV_PIX_FMT_YUV420P && f->format != AV_PIX_FMT_YUVJ420P))
        DIE("the clip is not 1080p 4:2:0");
      std::vector<uint8_t> nv12(arrived.size());
      for (int y = 0; y < HEIGHT; y++)
        memcpy(&nv12[(size_t)y * WIDTH], f->data[0] + (size_t)y * f->linesize[0], WIDTH);
      for (int y = 0; y < HEIGHT / 2; y++)
        for (int x = 0; x < WIDTH / 2; x++)
          for (int c = 0; c < 2; c++)
            nv12[(size_t)(HEIGHT + y) * WIDTH + 2 * x + c] =
                f->data[1 + c][(size_t)y * f->linesize[1 + c] + x];
      pictures.push_back(std::move(nv12));
    }
  }
  void skip() override { next = (next + 1) % pictures.size(); }
  bool decode() override {
    memcpy(arrived.data(), pictures[next].data(), arrived.size());
    skip();
    convert(arrived.data());
    return true;
  }
};

struct Row {
  int stream;
  long epoch;
  double release, start, done, cpu_ms;
  uint64_t bytes;
  double throttled_ms;
  const char* outcome;
  long active;
};

int main(int argc, char** argv) {
  std::map<std::string, std::string> o{{"hz", "30"},     {"mode", "decoded"}, {"cpu-ms", "0"},
                                       {"cap-mbps", "0"}, {"clip", ""}};
  for (int i = 1; i + 1 < argc; i += 2) o[argv[i] + 2] = argv[i + 1];
  for (const char* k : {"streams", "cpus", "out", "ready"})
    if (!o.count(k)) DIE("missing --%s", k);
  const bool arithmetic = o["mode"] == "arithmetic";
  const bool hardware = o["mode"] == "hardware", decoded = o["mode"] == "decoded";
  if (!arithmetic && !hardware && !decoded && o["mode"] != "software") DIE("unknown mode %s", o["mode"].c_str());
  const int streams = atoi(o["streams"].c_str());
  const double period = 1 / atof(o["hz"].c_str()), cpu_s = atof(o["cpu-ms"].c_str()) / 1e3;
  if (arithmetic && cpu_s <= 0) DIE("arithmetic needs --cpu-ms");
  std::vector<int> cpus;
  for (char* s = strtok(&o["cpus"][0], ","); s; s = strtok(nullptr, ",")) cpus.push_back(atoi(s));
  const double share = atof(o["cap-mbps"].c_str()) * 1e6 / cpus.size();

  av_log_set_level(AV_LOG_QUIET);  // a dropped frame makes the decoder complain about references
  signal(SIGTERM, on_stop);
  signal(SIGINT, on_stop);
  struct sigaction overflow{};
  overflow.sa_sigaction = on_overflow;
  overflow.sa_flags = SA_SIGINFO | SA_RESTART;
  sigaction(SIGRTMIN, &overflow, nullptr);

  cpu_set_t all;  // GStreamer's threads inherit this; the workers below narrow it to one CPU each
  CPU_ZERO(&all);
  for (int cpu : cpus) CPU_SET(cpu, &all);
  if (sched_setaffinity(0, sizeof all, &all)) DIE("cannot use the CPUs in --cpus");
  std::vector<Camera*> cameras;
  cv::setNumThreads(1);
  if (hardware) {
    gst_init(nullptr, nullptr);
    for (int s = 0; s < streams; s++) cameras.push_back(new HardwareCamera(o["clip"]));
  } else if (decoded) {
    const Clip clip = read_clip(o["clip"].c_str());
    cameras.resize(streams);
    std::vector<std::thread> loaders;
    for (size_t w = 0; w < cpus.size(); w++)
      loaders.emplace_back([&, w] {
        for (int s = w; s < streams; s += cpus.size()) cameras[s] = new DecodedCamera(s, clip);
      });
    for (auto& t : loaders) t.join();
  } else if (!arithmetic) {
    const Clip clip = read_clip(o["clip"].c_str());
    for (int s = 0; s < streams; s++) cameras.push_back(new SoftwareCamera(s, clip));
  }

  std::vector<std::vector<Row>> rows(cpus.size());
  std::vector<std::thread> threads;
  std::atomic<int> warm{0};
  std::atomic<double> first{0};
  std::atomic<float> sink{0};
  for (size_t w = 0; w < cpus.size(); w++)
    threads.emplace_back([&, w] {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cpus[w], &set);
      if (sched_setaffinity(0, sizeof set, &set)) DIE("cannot use CPU %d", cpus[w]);
      rows[w].reserve(1 << 18);
      for (int s = w; s < streams && !arithmetic; s += cpus.size())
        for (int k = 0; k < 4 + s * 13 % 60; k++) cameras[s]->decode();  // each its own phase
      start_meter(share);
      warm++;
      while (first == 0 && !stopping) usleep(200);
      for (long epoch = 0; !stopping; epoch++) {
        const double release = first + epoch * period;
        sleep_until(release);
        for (int s = w; s < streams && !stopping; s += cpus.size()) {
          Row row{s, epoch, release, now(), 0, 0, 0, 0, "ok", 0};
          if (row.start >= release + period) {
            row.outcome = "dropped";
            row.done = row.start;
            if (!arithmetic) cameras[s]->skip();
            rows[w].push_back(row);
            continue;
          }
          const double cpu = clock_s(CLOCK_THREAD_CPUTIME_ID), throttled = meter.throttled;
          const uint64_t bytes = traffic();
          if (arithmetic) {
            sink = spin(cpu_s);
          } else if (cameras[s]->decode()) {
            row.active = cameras[s]->motion();
          } else {
            row.outcome = "no picture";
          }
          row.done = now();
          row.cpu_ms = (clock_s(CLOCK_THREAD_CPUTIME_ID) - cpu) * 1e3;
          row.bytes = traffic() - bytes;
          row.throttled_ms = (meter.throttled - throttled) * 1e3;
          rows[w].push_back(row);
        }
      }
    });
  while (warm < (int)cpus.size() && !stopping) usleep(1000);
  const double start = now() + 0.2;
  first = start;
  if (FILE* ready = fopen(o["ready"].c_str(), "w")) {
    fprintf(ready, "{\"pid\": %d, \"mode\": \"%s\", \"t_first_release\": %.6f}\n", getpid(),
            o["mode"].c_str(), start);
    fclose(ready);
  }
  for (auto& t : threads) t.join();
  FILE* out = fopen(o["out"].c_str(), "w");
  if (!out) DIE("cannot write %s", o["out"].c_str());
  fprintf(out, "stream,epoch,t_release,t_start,t_done,cpu_ms,bytes,throttled_ms,outcome,active\n");
  for (auto& part : rows)
    for (const Row& r : part)
      fprintf(out, "%d,%ld,%.6f,%.6f,%.6f,%.3f,%lu,%.3f,%s,%ld\n", r.stream, r.epoch, r.release,
              r.start, r.done, r.cpu_ms, (unsigned long)r.bytes, r.throttled_ms, r.outcome,
              r.active);
  if (fclose(out)) return 1;
  _exit(0);  // NVIDIA's decoder library can crash while it is being unloaded
}
