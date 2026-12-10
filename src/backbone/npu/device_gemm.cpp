// See device_gemm.hpp. Adapted from lfm3-gufo-extension npu/dense.cpp at
// cd7b8514 (v0.7.0, MIT, Copyright (c) 2026 gufo contributors): one
// process-wide NPU (opened once and kept for the process, like the NPU
// context), Q8Gemm for Q8_0 planes and BfpGemm for bfp16 copies, the rows
// padded and repeated per plane. Changed: the arenas are sized from the
// model's products (plan.hpp) instead of lfm3's fixed 3 GiB and 2 GiB, only
// the programs the formats need are opened, BF16 weights go to BfpGemm
// through its bf16 upload, and q8_quant.hpp packs the Q8_0 planes (shared
// with the emulation).
#include "src/backbone/npu/device_gemm.hpp"

#include <algorithm>
#include <exception>
#include <gufo/ext/experimental/npu.hpp>
#include <span>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "src/backbone/config.hpp"
#include "src/backbone/npu/gemm.hpp"
#include "src/backbone/npu/npu_backbone.hpp"
#include "src/backbone/npu/plan.hpp"
#include "src/backbone/npu/q8_quant.hpp"

namespace gufo::models::qwen3_guard::backbone::npu {
namespace {

// The process's NPU and programs (lfm3 Dense::Open): opened by the first
// user and never closed. The arenas are sized by that first user; matrices
// are never freed, so the process holds one npu backbone (a second is
// refused) and the device test opens its Gemm before the backbone.
struct Device {
  gufo::npu::Device device = gufo::npu::Device::Open();
  gufo::npu::Q8Gemm q8;
  gufo::npu::BfpGemm bfp;
  std::mutex mutex;  // uploads and Q8 runs (BfpGemm::Run has its own lanes)
};
std::mutex g_open;
Device* g_device = nullptr;
bool g_backbone = false;

// Opens the NPU and, if not open yet, Q8Gemm with an arena for `q8_bytes`
// and BfpGemm with one for `bfp_bytes` of matrices (0: not needed).
Device& Open(std::size_t q8_bytes, std::size_t bfp_bytes) {
  if (g_device == nullptr)
    g_device = new Device();  // lives for the process, as lfm3's Dense
  Device& d = *g_device;
  if (q8_bytes > 0 && !d.q8)
    d.q8 = gufo::npu::Q8Gemm::Open(d.device, gufo::npu::FindDesign("q8gemm"),
                                   plan::DeviceArenaBytes(q8_bytes));
  if (bfp_bytes > 0 && !d.bfp)
    d.bfp = gufo::npu::BfpGemm::Open(d.device, gufo::npu::FindDesign("bfpgemm"),
                                     plan::DeviceArenaBytes(bfp_bytes));
  return d;
}

// The matrices' bytes in each program for the formats `f` uses.
std::size_t Q8Bytes(const Config& cfg, const NpuFormats& f) {
  std::size_t b = 0;
  for (const NpuFormat q : {NpuFormat::kQ8x2, NpuFormat::kQ8x1})
    if (f.Uses(q))
      b += plan::ModelArenaBytes(cfg, q);
  return b;
}
std::size_t BfpBytes(const Config& cfg, const NpuFormats& f) {
  return f.Uses(NpuFormat::kBfp16) ? plan::ModelArenaBytes(cfg, NpuFormat::kBfp16) : 0;
}

class DeviceGemm final : public Gemm {
public:
  DeviceGemm(Device& d, int threads) : d_(d), threads_(threads) {}

  int Upload(NpuFormat format, int n, int k,
             const std::uint16_t* bf16) override {
    Matrix m;
    m.format = format;
    m.k = k;
    std::lock_guard lock(d_.mutex);
    if (format == NpuFormat::kBfp16) {
      m.kp = k;
      m.id = d_.bfp.UploadBf16(
          n, k,
          std::span<const std::uint16_t>(bf16, static_cast<std::size_t>(n) * k));
      bytes_ += plan::BfpArenaBytes(n, k);
    } else {
      const int planes = format == NpuFormat::kQ8x2 ? 2 : 1;
      const Q8Planes q = QuantizeQ8(bf16, n, k, planes, threads_);
      m.kp = q.kp;
      m.planes = planes;
      m.id = d_.q8.Upload(n, q.Width(), q.codes, q.scales);
      bytes_ += plan::Q8ArenaBytes(n, q.Width());
    }
    matrices_.push_back(m);
    return static_cast<int>(matrices_.size()) - 1;
  }

  void Run(int id, const float* x, int rows, float* y) override {
    const Matrix& m = matrices_.at(static_cast<std::size_t>(id));
    if (rows <= 0)
      return;
    if (m.format == NpuFormat::kBfp16) {
      d_.bfp.Run(gufo::npu::BfpGemm::Call{m.id, x, rows, y});
      return;
    }
    std::vector<float> buf;
    const float* xs = ExpandRows(x, rows, m.k, m.kp, m.planes, buf);
    std::lock_guard lock(d_.mutex);
    d_.q8.Run(m.id, xs, rows, y);
  }

  [[nodiscard]] std::size_t WeightBytes() const override { return bytes_; }
  [[nodiscard]] std::string Describe() const override {
    std::ostringstream s;
    s << "the XDNA NPU (" << d_.device.name() << "; gufo Q8Gemm/BfpGemm)";
    return s.str();
  }

private:
  struct Matrix {
    NpuFormat format{NpuFormat::kQ8x2};
    int id{-1}, k{0}, kp{0}, planes{1};
  };
  Device& d_;
  int threads_{1};
  std::vector<Matrix> matrices_;
  std::size_t bytes_{0};
};

}  // namespace

int UsableNpuDevices() {
  try {
    return static_cast<int>(gufo::npu::ProbeDevices().size());
  } catch (const std::exception&) {
    return 0;
  }
}

std::unique_ptr<Gemm> OpenDeviceGemm(const Config& cfg, int threads,
                                     std::string* err) {
  try {
    std::lock_guard lock(g_open);
    // Room for the whole model in every format, so a backbone fits beside
    // the test's matrices.
    Device& d = Open(plan::ModelArenaBytes(cfg, NpuFormat::kQ8x2) +
                         plan::ModelArenaBytes(cfg, NpuFormat::kQ8x1),
                     plan::ModelArenaBytes(cfg, NpuFormat::kBfp16));
    return std::make_unique<DeviceGemm>(d, std::max(1, threads));
  } catch (const std::exception& e) {
    if (err != nullptr)
      *err = std::string("npu backend: ") + e.what();
    return nullptr;
  }
}

std::unique_ptr<Backbone> CreateDeviceNpuBackbone(
    const std::string& dir, const BackboneOptions& options, std::string* err) {
  Config cfg;
  if (!ReadConfig(dir, &cfg, err))
    return nullptr;
  try {
    std::unique_lock lock(g_open);
    if (g_backbone) {
      if (err != nullptr)
        *err = "the npu backend holds one model per process (its NPU arenas are "
               "not freed)";
      return nullptr;
    }
    Device& d = Open(Q8Bytes(cfg, options.npu_formats), BfpBytes(cfg, options.npu_formats));
    g_backbone = true;
    lock.unlock();
    const unsigned hw = std::thread::hardware_concurrency();
    const int threads = options.threads > 0 ? options.threads
                                            : static_cast<int>(hw == 0 ? 1 : hw);
    return CreateNpuBackbone(dir, options, std::make_unique<DeviceGemm>(d, threads),
                             err);
  } catch (const std::exception& e) {
    if (err != nullptr)
      *err = std::string("npu backend: ") + e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::qwen3_guard::backbone::npu
