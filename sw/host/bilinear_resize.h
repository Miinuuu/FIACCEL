#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace fiaccel {

// Separable Q8 fixed-point bilinear resizer with a persistent worker pool.
// Uses pixel-center mapping ((i + 0.5) * src / dst - 0.5, border-clamped)
// and exact rounding ((sum + 32768) >> 16).
class BilinearResizer {
    struct AxisTap {
        uint32_t i0;
        uint32_t i1;
        uint16_t w0;
        uint16_t w1;
    };

    unsigned src_w_, src_h_, dst_w_, dst_h_;
    unsigned threads_;
    std::vector<AxisTap> x_taps_;
    std::vector<AxisTap> y_taps_;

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
    BilinearResizer(unsigned src_w, unsigned src_h, unsigned dst_w, unsigned dst_h, unsigned num_threads = 4);
    ~BilinearResizer();
    BilinearResizer(const BilinearResizer&) = delete;
    BilinearResizer& operator=(const BilinearResizer&) = delete;

    unsigned src_width() const noexcept { return src_w_; }
    unsigned src_height() const noexcept { return src_h_; }
    unsigned dst_width() const noexcept { return dst_w_; }
    unsigned dst_height() const noexcept { return dst_h_; }
    unsigned threads() const noexcept { return threads_; }

    // Fused RGB24 (src_w x src_h x 3) -> 0x00BBGGRR uint32 (dst_w x dst_h).
    void downscale_rgb24_to_xrgb32(const uint8_t* src_rgb24, uint32_t* dst_xrgb32);

    // Fused 0x00BBGGRR uint32 (src_w x src_h) -> RGB24 (dst_w x dst_h x 3).
    void upscale_xrgb32_to_rgb24(const uint32_t* src_xrgb32, uint8_t* dst_rgb24);
};

}  // namespace fiaccel
