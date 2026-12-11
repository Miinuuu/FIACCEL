#include "bilinear_resize.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace fiaccel {
namespace {

std::vector<uint16_t>& thread_row_buf(unsigned idx, std::size_t size) {
    thread_local std::vector<uint16_t> bufs[2];
    auto& buf = bufs[idx & 1u];
    if (buf.size() < size) buf.resize(size);
    return buf;
}

}  // namespace

BilinearResizer::BilinearResizer(unsigned src_w, unsigned src_h, unsigned dst_w, unsigned dst_h, unsigned num_threads)
    : src_w_(src_w), src_h_(src_h), dst_w_(dst_w), dst_h_(dst_h),
      threads_(std::max(1u, std::min(num_threads, std::max(1u, dst_h)))) {
    if (!src_w_ || !src_h_ || !dst_w_ || !dst_h_) {
        throw std::runtime_error("BilinearResizer dimensions must be positive");
    }
    auto build_axis = [](unsigned src_n, unsigned dst_n) {
        std::vector<AxisTap> taps(dst_n);
        const double scale = double(src_n) / double(dst_n);
        for (unsigned i = 0; i < dst_n; ++i) {
            double coord = (double(i) + 0.5) * scale - 0.5;
            if (coord < 0.0) coord = 0.0;
            const double max_coord = double(src_n - 1);
            if (coord > max_coord) coord = max_coord;
            const auto i0 = static_cast<unsigned>(std::floor(coord));
            const unsigned i1 = std::min(i0 + 1u, src_n - 1u);
            long w1 = std::llround((coord - double(i0)) * 256.0);
            if (w1 < 0) w1 = 0;
            if (w1 > 256) w1 = 256;
            taps[i] = AxisTap{i0, i1, static_cast<uint16_t>(256 - w1), static_cast<uint16_t>(w1)};
        }
        return taps;
    };
    x_taps_ = build_axis(src_w_, dst_w_);
    y_taps_ = build_axis(src_h_, dst_h_);

    if (threads_ > 1) {
        workers_.reserve(threads_ - 1);
        for (unsigned i = 1; i < threads_; ++i) {
            workers_.emplace_back(&BilinearResizer::worker_loop, this, i);
        }
    }
}

BilinearResizer::~BilinearResizer() {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            ++generation_;
        }
        work_cv_.notify_all();
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
    }
}

void BilinearResizer::worker_loop(unsigned worker_index) {
    uint64_t seen_generation = 0;
    while (true) {
        std::function<void(unsigned, unsigned)> job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_cv_.wait(lock, [&] { return generation_ != seen_generation; });
            seen_generation = generation_;
            if (stop_) return;
            job = current_job_;
        }
        const unsigned y_begin = (dst_h_ * worker_index) / threads_;
        const unsigned y_end = (dst_h_ * (worker_index + 1)) / threads_;
        job(y_begin, y_end);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (--pending_workers_ == 0) done_cv_.notify_one();
        }
    }
}

void BilinearResizer::dispatch(const std::function<void(unsigned, unsigned)>& job) {
    if (threads_ <= 1) {
        job(0, dst_h_);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        current_job_ = job;
        pending_workers_ = threads_ - 1;
        ++generation_;
    }
    work_cv_.notify_all();
    const unsigned y_end = dst_h_ / threads_;
    job(0, y_end);
    {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [&] { return pending_workers_ == 0; });
    }
}

void BilinearResizer::downscale_rgb24_to_xrgb32(const uint8_t* src_rgb24, uint32_t* dst_xrgb32) {
    if (src_w_ == dst_w_ && src_h_ == dst_h_) {
        const std::size_t row_pixels = dst_w_;
        dispatch([=](unsigned y_begin, unsigned y_end) {
            for (unsigned y = y_begin; y < y_end; ++y) {
                const uint8_t* src_row = src_rgb24 + std::size_t(y) * row_pixels * 3;
                uint32_t* dst_row = dst_xrgb32 + std::size_t(y) * row_pixels;
                for (std::size_t x = 0; x < row_pixels; ++x) {
                    dst_row[x] = uint32_t(src_row[3 * x]) |
                                 (uint32_t(src_row[3 * x + 1]) << 8) |
                                 (uint32_t(src_row[3 * x + 2]) << 16);
                }
            }
        });
        return;
    }

    const unsigned src_w = src_w_;
    const unsigned dst_w = dst_w_;
    const AxisTap* xtaps = x_taps_.data();
    const AxisTap* ytaps = y_taps_.data();

    dispatch([=](unsigned y_begin, unsigned y_end) {
        auto& b0 = thread_row_buf(0, std::size_t(dst_w) * 3);
        auto& b1 = thread_row_buf(1, std::size_t(dst_w) * 3);
        uint16_t* p0 = b0.data();
        uint16_t* p1 = b1.data();
        int cached_y0 = -1;
        int cached_y1 = -1;

        auto horiz_row = [&](uint32_t sy, uint16_t* out) {
            const uint8_t* srow = src_rgb24 + std::size_t(sy) * src_w * 3;
            for (unsigned x = 0; x < dst_w; ++x) {
                const AxisTap t = xtaps[x];
                const uint8_t* c0 = srow + std::size_t(t.i0) * 3;
                const uint8_t* c1 = srow + std::size_t(t.i1) * 3;
                const uint32_t w0 = t.w0;
                const uint32_t w1 = t.w1;
                out[3 * x + 0] = static_cast<uint16_t>(c0[0] * w0 + c1[0] * w1);
                out[3 * x + 1] = static_cast<uint16_t>(c0[1] * w0 + c1[1] * w1);
                out[3 * x + 2] = static_cast<uint16_t>(c0[2] * w0 + c1[2] * w1);
            }
        };

        for (unsigned y = y_begin; y < y_end; ++y) {
            const AxisTap yt = ytaps[y];
            const int sy0 = static_cast<int>(yt.i0);
            const int sy1 = static_cast<int>(yt.i1);
            if (sy0 == cached_y1) {
                std::swap(p0, p1);
                std::swap(cached_y0, cached_y1);
            }
            if (sy0 != cached_y0) {
                horiz_row(yt.i0, p0);
                cached_y0 = sy0;
            }
            const uint16_t* p1_use = p0;
            if (sy1 != sy0) {
                if (sy1 != cached_y1) {
                    horiz_row(yt.i1, p1);
                    cached_y1 = sy1;
                }
                p1_use = p1;
            }

            const uint32_t wy0 = yt.w0;
            const uint32_t wy1 = yt.w1;
            uint32_t* drow = dst_xrgb32 + std::size_t(y) * dst_w;
            for (unsigned x = 0; x < dst_w; ++x) {
                const uint32_t r = (uint32_t(p0[3 * x + 0]) * wy0 + uint32_t(p1_use[3 * x + 0]) * wy1 + 32768u) >> 16;
                const uint32_t g = (uint32_t(p0[3 * x + 1]) * wy0 + uint32_t(p1_use[3 * x + 1]) * wy1 + 32768u) >> 16;
                const uint32_t b = (uint32_t(p0[3 * x + 2]) * wy0 + uint32_t(p1_use[3 * x + 2]) * wy1 + 32768u) >> 16;
                drow[x] = r | (g << 8) | (b << 16);
            }
        }
    });
}

void BilinearResizer::upscale_xrgb32_to_rgb24(const uint32_t* src_xrgb32, uint8_t* dst_rgb24) {
    if (src_w_ == dst_w_ && src_h_ == dst_h_) {
        const std::size_t row_pixels = dst_w_;
        dispatch([=](unsigned y_begin, unsigned y_end) {
            for (unsigned y = y_begin; y < y_end; ++y) {
                const uint32_t* src_row = src_xrgb32 + std::size_t(y) * row_pixels;
                uint8_t* dst_row = dst_rgb24 + std::size_t(y) * row_pixels * 3;
                for (std::size_t x = 0; x < row_pixels; ++x) {
                    const uint32_t px = src_row[x];
                    dst_row[3 * x + 0] = static_cast<uint8_t>(px & 255u);
                    dst_row[3 * x + 1] = static_cast<uint8_t>((px >> 8) & 255u);
                    dst_row[3 * x + 2] = static_cast<uint8_t>((px >> 16) & 255u);
                }
            }
        });
        return;
    }

    const unsigned src_w = src_w_;
    const unsigned dst_w = dst_w_;
    const AxisTap* xtaps = x_taps_.data();
    const AxisTap* ytaps = y_taps_.data();

    dispatch([=](unsigned y_begin, unsigned y_end) {
        auto& b0 = thread_row_buf(0, std::size_t(dst_w) * 3);
        auto& b1 = thread_row_buf(1, std::size_t(dst_w) * 3);
        uint16_t* p0 = b0.data();
        uint16_t* p1 = b1.data();
        int cached_y0 = -1;
        int cached_y1 = -1;

        auto horiz_row = [&](uint32_t sy, uint16_t* out) {
            const uint32_t* srow = src_xrgb32 + std::size_t(sy) * src_w;
            for (unsigned x = 0; x < dst_w; ++x) {
                const AxisTap t = xtaps[x];
                const uint32_t c0 = srow[t.i0];
                const uint32_t c1 = srow[t.i1];
                const uint32_t w0 = t.w0;
                const uint32_t w1 = t.w1;
                out[3 * x + 0] = static_cast<uint16_t>((c0 & 255u) * w0 + (c1 & 255u) * w1);
                out[3 * x + 1] = static_cast<uint16_t>(((c0 >> 8) & 255u) * w0 + ((c1 >> 8) & 255u) * w1);
                out[3 * x + 2] = static_cast<uint16_t>(((c0 >> 16) & 255u) * w0 + ((c1 >> 16) & 255u) * w1);
            }
        };

        const std::size_t row_channels = std::size_t(dst_w) * 3;
        for (unsigned y = y_begin; y < y_end; ++y) {
            const AxisTap yt = ytaps[y];
            const int sy0 = static_cast<int>(yt.i0);
            const int sy1 = static_cast<int>(yt.i1);
            if (sy0 == cached_y1) {
                std::swap(p0, p1);
                std::swap(cached_y0, cached_y1);
            }
            if (sy0 != cached_y0) {
                horiz_row(yt.i0, p0);
                cached_y0 = sy0;
            }
            const uint16_t* p1_use = p0;
            if (sy1 != sy0) {
                if (sy1 != cached_y1) {
                    horiz_row(yt.i1, p1);
                    cached_y1 = sy1;
                }
                p1_use = p1;
            }

            const uint32_t wy0 = yt.w0;
            const uint32_t wy1 = yt.w1;
            uint8_t* drow = dst_rgb24 + std::size_t(y) * row_channels;
            for (std::size_t i = 0; i < row_channels; ++i) {
                drow[i] = static_cast<uint8_t>((uint32_t(p0[i]) * wy0 + uint32_t(p1_use[i]) * wy1 + 32768u) >> 16);
            }
        }
    });
}

}  // namespace fiaccel
