#pragma once
#include "bilinear_resize.h"
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fiaccel {

enum class ScaleMode {
    Rgb,   // Downscale RGB -> infer & synthesize at kernel resolution -> upscale RGB midpoint
    Flow,  // Downscale RGB -> infer low-res flow/mask -> upscale flow/mask -> warp original HR frames
};

ScaleMode parse_scale_mode(const std::string& name);
const char* scale_mode_name(ScaleMode mode) noexcept;

// Row-wise multi-threaded Q1.14 flow/mask upscaler + high-resolution RTL-exact
// Q8 bilinear warper/blender.
// Input flow_lr_q14 has interleaved [flow_x, flow_y, mask] int16 Q1.14 entries
// (range [-16384, +16384]) at flow_w x flow_h. When flow_w == io_w && flow_h == io_h,
// synthesis matches fi_synth.v and hardware_qat.integer_synthesis bit-for-bit.
class FlowUpscaleSynthesizer {
    struct TapSpan {
        uint32_t offset;
        uint16_t count;
    };
    struct AxisPlan {
        std::vector<TapSpan> spans;
        std::vector<uint32_t> indices;
        std::vector<int16_t> weights;  // Q12 fixed-point, exact sum == 4096
        uint32_t max_taps = 0;
    };

    unsigned flow_w_, flow_h_, io_w_, io_h_;
    unsigned threads_;
    ResizeFilter filter_;
    unsigned pixel_flow_scale_ = 0;
    AxisPlan x_plan_;
    AxisPlan y_plan_;

    std::mutex mutex_;
    std::condition_variable work_cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
    std::function<void(unsigned, unsigned)> current_job_;
    uint64_t generation_ = 0;
    unsigned pending_workers_ = 0;
    bool stop_ = false;

    void worker_loop(unsigned worker_index);
    void dispatch(const std::function<void(unsigned, unsigned)>& job);

public:
    FlowUpscaleSynthesizer(unsigned flow_w, unsigned flow_h, unsigned io_w, unsigned io_h,
                           unsigned num_threads = 4, ResizeFilter filter = ResizeFilter::Bilinear,
                           unsigned pixel_flow_scale = 0);
    ~FlowUpscaleSynthesizer();
    FlowUpscaleSynthesizer(const FlowUpscaleSynthesizer&) = delete;
    FlowUpscaleSynthesizer& operator=(const FlowUpscaleSynthesizer&) = delete;

    unsigned flow_width() const noexcept { return flow_w_; }
    unsigned flow_height() const noexcept { return flow_h_; }
    unsigned io_width() const noexcept { return io_w_; }
    unsigned io_height() const noexcept { return io_h_; }
    unsigned threads() const noexcept { return threads_; }
    ResizeFilter filter() const noexcept { return filter_; }

    // Upscale low-res Q1.14 [flow_x, flow_y, mask] and synthesize HR RGB24 midpoint
    // directly from original HR previous/current RGB24 frames.
    void synthesize_midpoint(const uint8_t* prev_hr_rgb24,
                             const uint8_t* curr_hr_rgb24,
                             const int16_t* flow_lr_q14,
                             uint8_t* out_hr_rgb24);
};

}  // namespace fiaccel
