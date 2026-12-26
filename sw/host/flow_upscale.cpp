#include "flow_upscale.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace fiaccel {
namespace {

struct FlowRowCache {
    std::vector<int32_t> data;
    std::vector<int> tags;
    std::size_t stride = 0;
    uint32_t slots = 0;

    void prepare(uint32_t num_slots, std::size_t row_stride) {
        slots = num_slots;
        stride = row_stride;
        const std::size_t needed = std::size_t(slots) * stride;
        if (data.size() < needed) data.resize(needed);
        tags.assign(slots, -1);
    }

    int32_t* row_ptr(uint32_t slot) noexcept {
        return data.data() + std::size_t(slot) * stride;
    }
};

FlowRowCache& thread_flow_cache() {
    thread_local FlowRowCache cache;
    return cache;
}

inline int64_t floor_rshift8(int64_t v) noexcept {
    return (v >= 0) ? (v >> 8) : -(((-v) + 255) >> 8);
}

inline int32_t round_q24_q14(int64_t acc) noexcept {
    constexpr int64_t half = 1LL << 23;
    const int64_t val = (acc >= 0) ? ((acc + half) >> 24) : -(((-acc) + half) >> 24);
    return static_cast<int32_t>(std::clamp<int64_t>(val, -16384, 16384));
}

void quantize_signed_q12(const std::vector<double>& raw, std::vector<int16_t>& out) {
    const std::size_t n = raw.size();
    out.resize(n);
    double total = 0.0;
    for (double v : raw) total += v;
    const double inv_total = (std::abs(total) > 1e-12) ? (1.0 / total) : 1.0;
    int sum = 0;
    std::size_t best = 0;
    double best_abs = -1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double norm = raw[i] * inv_total;
        const int q = static_cast<int>(std::llround(norm * 4096.0));
        out[i] = static_cast<int16_t>(q);
        sum += q;
        if (std::abs(norm) > best_abs) {
            best_abs = std::abs(norm);
            best = i;
        }
    }
    if (n > 0 && sum != 4096) {
        out[best] = static_cast<int16_t>(out[best] + (4096 - sum));
    }
}

inline void sample_q8_rgb24(const uint8_t* img, unsigned w, unsigned h,
                            int64_t xq, int64_t yq, uint32_t out_q16[3]) noexcept {
    const int64_t max_xq = int64_t(w - 1) * 256;
    const int64_t max_yq = int64_t(h - 1) * 256;
    xq = std::clamp<int64_t>(xq, 0, max_xq);
    yq = std::clamp<int64_t>(yq, 0, max_yq);
    const unsigned x0 = static_cast<unsigned>(xq >> 8);
    const unsigned y0 = static_cast<unsigned>(yq >> 8);
    const uint32_t xf = static_cast<uint32_t>(xq & 255);
    const uint32_t yf = static_cast<uint32_t>(yq & 255);
    const unsigned x1 = std::min(x0 + 1u, w - 1u);
    const unsigned y1 = std::min(y0 + 1u, h - 1u);
    const uint32_t w00 = (256u - xf) * (256u - yf);
    const uint32_t w10 = xf * (256u - yf);
    const uint32_t w01 = (256u - xf) * yf;
    const uint32_t w11 = xf * yf;
    const uint8_t* p00 = img + (std::size_t(y0) * w + x0) * 3;
    const uint8_t* p10 = img + (std::size_t(y0) * w + x1) * 3;
    const uint8_t* p01 = img + (std::size_t(y1) * w + x0) * 3;
    const uint8_t* p11 = img + (std::size_t(y1) * w + x1) * 3;
    for (int c = 0; c < 3; ++c) {
        out_q16[c] = uint32_t(p00[c]) * w00 + uint32_t(p10[c]) * w10 +
                     uint32_t(p01[c]) * w01 + uint32_t(p11[c]) * w11;
    }
}

inline void warp_and_blend_pixel(const uint8_t* prev_hr, const uint8_t* curr_hr,
                                 unsigned io_w, unsigned io_h,
                                 unsigned scale_x, unsigned scale_y,
                                 unsigned x, unsigned y,
                                 int32_t dx, int32_t dy, int32_t mask,
                                 uint8_t* dst_rgb) noexcept {
    const int64_t sx = floor_rshift8(int64_t(dx) * int64_t(scale_x));
    const int64_t sy = floor_rshift8(int64_t(dy) * int64_t(scale_y));
    const int64_t xq = int64_t(x) * 256;
    const int64_t yq = int64_t(y) * 256;
    uint32_t a[3], b[3];
    sample_q8_rgb24(prev_hr, io_w, io_h, xq - sx, yq - sy, a);
    sample_q8_rgb24(curr_hr, io_w, io_h, xq + sx, yq + sy, b);
    const uint64_t alpha = static_cast<uint64_t>(std::clamp<int32_t>(16384 + mask, 0, 32768));
    const uint64_t beta = 32768u - alpha;
    for (int c = 0; c < 3; ++c) {
        const uint64_t blended = (uint64_t(a[c]) * alpha + uint64_t(b[c]) * beta + (1ULL << 30)) >> 31;
        dst_rgb[c] = static_cast<uint8_t>(blended > 255u ? 255u : blended);
    }
}

}  // namespace

ScaleMode parse_scale_mode(const std::string& name) {
    if (name == "rgb") return ScaleMode::Rgb;
    if (name == "flow") return ScaleMode::Flow;
    throw std::runtime_error("Unsupported scale mode (expected rgb or flow): " + name);
}

const char* scale_mode_name(ScaleMode mode) noexcept {
    switch (mode) {
        case ScaleMode::Rgb: return "rgb";
        case ScaleMode::Flow: return "flow";
    }
    return "rgb";
}

FlowUpscaleSynthesizer::FlowUpscaleSynthesizer(unsigned flow_w, unsigned flow_h,
                                               unsigned io_w, unsigned io_h,
                                               unsigned num_threads, ResizeFilter filter,
                                               unsigned pixel_flow_scale)
    : flow_w_(flow_w), flow_h_(flow_h), io_w_(io_w), io_h_(io_h),
      threads_(std::max(1u, std::min(num_threads, std::max(1u, io_h)))),
      filter_(filter), pixel_flow_scale_(pixel_flow_scale) {
    if (!flow_w_ || !flow_h_ || !io_w_ || !io_h_) {
        throw std::runtime_error("FlowUpscaleSynthesizer dimensions must be positive");
    }
    if (filter_ == ResizeFilter::Area) {
        throw std::runtime_error("FlowUpscaleSynthesizer supports bilinear or bicubic upscale filters");
    }

    auto build_align_corners_plan = [](unsigned src_n, unsigned dst_n, ResizeFilter f) {
        AxisPlan plan;
        plan.spans.resize(dst_n);
        std::vector<uint32_t> tmp_idx;
        std::vector<double> tmp_w;
        std::vector<int16_t> tmp_q;
        for (unsigned i = 0; i < dst_n; ++i) {
            tmp_idx.clear();
            tmp_w.clear();
            const double coord = (dst_n <= 1 || src_n <= 1)
                ? 0.0
                : (double(i) * double(src_n - 1) / double(dst_n - 1));
            if (f == ResizeFilter::Bicubic) {
                const int base = static_cast<int>(std::floor(coord));
                const double t = coord - double(base);
                const double cw[4] = {
                    ((-0.5 * t + 1.0) * t - 0.5) * t,
                    ((1.5 * t - 2.5) * t) * t + 1.0,
                    ((-1.5 * t + 2.0) * t + 0.5) * t,
                    ((0.5 * t - 0.5) * t) * t,
                };
                for (int m = 0; m < 4; ++m) {
                    const int clamped = std::clamp(base + m - 1, 0, static_cast<int>(src_n - 1));
                    const auto idx = static_cast<uint32_t>(clamped);
                    if (!tmp_idx.empty() && tmp_idx.back() == idx) {
                        tmp_w.back() += cw[m];
                    } else {
                        tmp_idx.push_back(idx);
                        tmp_w.push_back(cw[m]);
                    }
                }
                quantize_signed_q12(tmp_w, tmp_q);
            } else {
                const unsigned i0 = static_cast<unsigned>(std::floor(coord));
                const unsigned i1 = std::min(i0 + 1u, src_n - 1u);
                const double frac = coord - double(i0);
                if (i0 == i1) {
                    tmp_idx.push_back(i0);
                    tmp_q.assign(1, int16_t(4096));
                } else {
                    const int q1 = std::clamp(static_cast<int>(std::llround(frac * 4096.0)), 0, 4096);
                    tmp_idx.push_back(i0);
                    tmp_idx.push_back(i1);
                    tmp_q = {static_cast<int16_t>(4096 - q1), static_cast<int16_t>(q1)};
                }
            }
            const auto offset = static_cast<uint32_t>(plan.indices.size());
            const auto count = static_cast<uint16_t>(tmp_idx.size());
            plan.spans[i] = TapSpan{offset, count};
            plan.indices.insert(plan.indices.end(), tmp_idx.begin(), tmp_idx.end());
            plan.weights.insert(plan.weights.end(), tmp_q.begin(), tmp_q.end());
            plan.max_taps = std::max<uint32_t>(plan.max_taps, count);
        }
        return plan;
    };

    if (flow_w_ != io_w_ || flow_h_ != io_h_) {
        x_plan_ = build_align_corners_plan(flow_w_, io_w_, filter_);
        y_plan_ = build_align_corners_plan(flow_h_, io_h_, filter_);
    }

    if (threads_ > 1) {
        workers_.reserve(threads_ - 1);
        for (unsigned i = 1; i < threads_; ++i) {
            workers_.emplace_back(&FlowUpscaleSynthesizer::worker_loop, this, i);
        }
    }
}

FlowUpscaleSynthesizer::~FlowUpscaleSynthesizer() {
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

void FlowUpscaleSynthesizer::worker_loop(unsigned worker_index) {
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
        const unsigned y_begin = (io_h_ * worker_index) / threads_;
        const unsigned y_end = (io_h_ * (worker_index + 1)) / threads_;
        job(y_begin, y_end);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (--pending_workers_ == 0) done_cv_.notify_one();
        }
    }
}

void FlowUpscaleSynthesizer::dispatch(const std::function<void(unsigned, unsigned)>& job) {
    if (threads_ <= 1) {
        job(0, io_h_);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        current_job_ = job;
        pending_workers_ = threads_ - 1;
        ++generation_;
    }
    work_cv_.notify_all();
    const unsigned y_end = io_h_ / threads_;
    job(0, y_end);
    {
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [&] { return pending_workers_ == 0; });
    }
}

void FlowUpscaleSynthesizer::synthesize_midpoint(const uint8_t* prev_hr_rgb24,
                                                 const uint8_t* curr_hr_rgb24,
                                                 const int16_t* flow_lr_q14,
                                                 uint8_t* out_hr_rgb24) {
    const unsigned io_w = io_w_;
    const unsigned io_h = io_h_;
    const unsigned scale_x = pixel_flow_scale_ ? pixel_flow_scale_ : (io_w - 1u);
    const unsigned scale_y = pixel_flow_scale_ ? pixel_flow_scale_ : (io_h - 1u);

    if (flow_w_ == io_w_ && flow_h_ == io_h_) {
        dispatch([=](unsigned y_begin, unsigned y_end) {
            for (unsigned y = y_begin; y < y_end; ++y) {
                const int16_t* frow = flow_lr_q14 + std::size_t(y) * io_w * 3;
                uint8_t* drow = out_hr_rgb24 + std::size_t(y) * io_w * 3;
                for (unsigned x = 0; x < io_w; ++x) {
                    const int32_t dx = std::clamp<int32_t>(frow[3 * x + 0], -16384, 16384);
                    const int32_t dy = std::clamp<int32_t>(frow[3 * x + 1], -16384, 16384);
                    const int32_t mask = std::clamp<int32_t>(frow[3 * x + 2], -16384, 16384);
                    warp_and_blend_pixel(prev_hr_rgb24, curr_hr_rgb24, io_w, io_h, scale_x, scale_y,
                                         x, y, dx, dy, mask, drow + std::size_t(x) * 3);
                }
            }
        });
        return;
    }

    const unsigned flow_w = flow_w_;
    const unsigned flow_h = flow_h_;
    const double rx = pixel_flow_scale_ ? (double(std::max(io_w, 2u) - 1u) / double(std::max(flow_w, 2u) - 1u)) : 1.0;
    const double ry = pixel_flow_scale_ ? (double(std::max(io_h, 2u) - 1u) / double(std::max(flow_h, 2u) - 1u)) : 1.0;
    const bool rescale_px = (pixel_flow_scale_ != 0u);
    const TapSpan* xspans = x_plan_.spans.data();
    const uint32_t* xidx = x_plan_.indices.data();
    const int16_t* xw = x_plan_.weights.data();
    const TapSpan* yspans = y_plan_.spans.data();
    const uint32_t* yidx = y_plan_.indices.data();
    const int16_t* yw = y_plan_.weights.data();
    const uint32_t cache_slots = std::max<uint32_t>(4u, y_plan_.max_taps + 2u);
    const std::size_t row_channels = std::size_t(io_w) * 3;

    dispatch([=](unsigned y_begin, unsigned y_end) {
        auto& cache = thread_flow_cache();
        cache.prepare(cache_slots, row_channels);
        thread_local std::vector<int64_t> acc;
        if (acc.size() < row_channels) acc.resize(row_channels);

        auto get_horiz_row = [&](uint32_t sy) -> const int32_t* {
            const uint32_t slot = sy % cache_slots;
            int32_t* out = cache.row_ptr(slot);
            if (cache.tags[slot] != static_cast<int>(sy)) {
                const int16_t* frow = flow_lr_q14 + std::size_t(sy) * flow_w * 3;
                for (unsigned x = 0; x < io_w; ++x) {
                    const TapSpan sp = xspans[x];
                    int32_t fx = 0, fy = 0, fm = 0;
                    if (sp.count == 2) {
                        const int16_t* c0 = frow + std::size_t(xidx[sp.offset]) * 3;
                        const int16_t* c1 = frow + std::size_t(xidx[sp.offset + 1]) * 3;
                        const int32_t w0 = xw[sp.offset];
                        const int32_t w1 = xw[sp.offset + 1];
                        fx = int32_t(c0[0]) * w0 + int32_t(c1[0]) * w1;
                        fy = int32_t(c0[1]) * w0 + int32_t(c1[1]) * w1;
                        fm = int32_t(c0[2]) * w0 + int32_t(c1[2]) * w1;
                    } else if (sp.count == 1) {
                        const int16_t* c0 = frow + std::size_t(xidx[sp.offset]) * 3;
                        const int32_t w0 = xw[sp.offset];
                        fx = int32_t(c0[0]) * w0;
                        fy = int32_t(c0[1]) * w0;
                        fm = int32_t(c0[2]) * w0;
                    } else {
                        for (uint16_t k = 0; k < sp.count; ++k) {
                            const int16_t* c = frow + std::size_t(xidx[sp.offset + k]) * 3;
                            const int32_t w = xw[sp.offset + k];
                            fx += int32_t(c[0]) * w;
                            fy += int32_t(c[1]) * w;
                            fm += int32_t(c[2]) * w;
                        }
                    }
                    out[3 * x + 0] = fx;
                    out[3 * x + 1] = fy;
                    out[3 * x + 2] = fm;
                }
                cache.tags[slot] = static_cast<int>(sy);
            }
            return out;
        };

        for (unsigned y = y_begin; y < y_end; ++y) {
            const TapSpan ysp = yspans[y];
            uint8_t* drow = out_hr_rgb24 + std::size_t(y) * row_channels;
            if (ysp.count == 2) {
                const int32_t* h0 = get_horiz_row(yidx[ysp.offset]);
                const int32_t* h1 = get_horiz_row(yidx[ysp.offset + 1]);
                const int64_t wy0 = yw[ysp.offset];
                const int64_t wy1 = yw[ysp.offset + 1];
                for (unsigned x = 0; x < io_w; ++x) {
                    const std::size_t base = std::size_t(x) * 3;
                    int32_t dx = round_q24_q14(int64_t(h0[base + 0]) * wy0 + int64_t(h1[base + 0]) * wy1);
                    int32_t dy = round_q24_q14(int64_t(h0[base + 1]) * wy0 + int64_t(h1[base + 1]) * wy1);
                    if (rescale_px) {
                        if (dx != 0) dx = static_cast<int32_t>(std::clamp<long long>(std::llround(double(dx) * rx), -16384LL, 16384LL));
                        if (dy != 0) dy = static_cast<int32_t>(std::clamp<long long>(std::llround(double(dy) * ry), -16384LL, 16384LL));
                    }
                    const int32_t mask = round_q24_q14(int64_t(h0[base + 2]) * wy0 + int64_t(h1[base + 2]) * wy1);
                    warp_and_blend_pixel(prev_hr_rgb24, curr_hr_rgb24, io_w, io_h, scale_x, scale_y,
                                         x, y, dx, dy, mask, drow + base);
                }
            } else if (ysp.count == 1) {
                const int32_t* h0 = get_horiz_row(yidx[ysp.offset]);
                const int64_t wy0 = yw[ysp.offset];
                for (unsigned x = 0; x < io_w; ++x) {
                    const std::size_t base = std::size_t(x) * 3;
                    int32_t dx = round_q24_q14(int64_t(h0[base + 0]) * wy0);
                    int32_t dy = round_q24_q14(int64_t(h0[base + 1]) * wy0);
                    if (rescale_px) {
                        if (dx != 0) dx = static_cast<int32_t>(std::clamp<long long>(std::llround(double(dx) * rx), -16384LL, 16384LL));
                        if (dy != 0) dy = static_cast<int32_t>(std::clamp<long long>(std::llround(double(dy) * ry), -16384LL, 16384LL));
                    }
                    const int32_t mask = round_q24_q14(int64_t(h0[base + 2]) * wy0);
                    warp_and_blend_pixel(prev_hr_rgb24, curr_hr_rgb24, io_w, io_h, scale_x, scale_y,
                                         x, y, dx, dy, mask, drow + base);
                }
            } else {
                std::fill_n(acc.data(), row_channels, int64_t(0));
                for (uint16_t k = 0; k < ysp.count; ++k) {
                    const int32_t* hrow = get_horiz_row(yidx[ysp.offset + k]);
                    const int64_t wy = yw[ysp.offset + k];
                    for (std::size_t i = 0; i < row_channels; ++i) {
                        acc[i] += int64_t(hrow[i]) * wy;
                    }
                }
                for (unsigned x = 0; x < io_w; ++x) {
                    int32_t dx = round_q24_q14(acc[3 * x + 0]);
                    int32_t dy = round_q24_q14(acc[3 * x + 1]);
                    if (rescale_px) {
                        if (dx != 0) dx = static_cast<int32_t>(std::clamp<long long>(std::llround(double(dx) * rx), -16384LL, 16384LL));
                        if (dy != 0) dy = static_cast<int32_t>(std::clamp<long long>(std::llround(double(dy) * ry), -16384LL, 16384LL));
                    }
                    const int32_t mask = round_q24_q14(acc[3 * x + 2]);
                    warp_and_blend_pixel(prev_hr_rgb24, curr_hr_rgb24, io_w, io_h, scale_x, scale_y,
                                         x, y, dx, dy, mask, drow + std::size_t(x) * 3);
                }
            }
        }
    });
}

}  // namespace fiaccel
