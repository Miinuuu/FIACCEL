#include "bilinear_resize.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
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

struct MultiTapCache {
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

MultiTapCache& thread_multi_cache() {
    thread_local MultiTapCache cache;
    return cache;
}

inline uint8_t round_q24_u8(int64_t acc) noexcept {
    if (acc <= 0) return 0u;
    const int64_t val = (acc + (1LL << 23)) >> 24;
    return static_cast<uint8_t>(val >= 255 ? 255 : val);
}

void quantize_nonneg_q12(const std::vector<double>& raw, std::vector<int16_t>& out) {
    const std::size_t n = raw.size();
    out.resize(n);
    double total = 0.0;
    for (double v : raw) total += v;
    if (total <= 0.0) {
        std::fill(out.begin(), out.end(), int16_t(0));
        if (!out.empty()) out[0] = 4096;
        return;
    }
    std::vector<double> frac(n);
    int sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double scaled = (raw[i] / total) * 4096.0;
        const int floored = static_cast<int>(std::floor(scaled));
        out[i] = static_cast<int16_t>(floored);
        frac[i] = scaled - double(floored);
        sum += floored;
    }
    int rem = 4096 - sum;
    if (rem > 0) {
        std::vector<std::size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return frac[a] > frac[b];
        });
        for (int k = 0; k < rem; ++k) {
            out[order[std::size_t(k) % n]] = static_cast<int16_t>(out[order[std::size_t(k) % n]] + 1);
        }
    }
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

}  // namespace

ResizeFilter parse_resize_filter(const std::string& name) {
    if (name == "bilinear") return ResizeFilter::Bilinear;
    if (name == "area") return ResizeFilter::Area;
    if (name == "bicubic") return ResizeFilter::Bicubic;
    throw std::runtime_error("Unsupported resize filter (expected bilinear, area, or bicubic): " + name);
}

const char* resize_filter_name(ResizeFilter filter) noexcept {
    switch (filter) {
        case ResizeFilter::Bilinear: return "bilinear";
        case ResizeFilter::Area: return "area";
        case ResizeFilter::Bicubic: return "bicubic";
    }
    return "bilinear";
}

BilinearResizer::BilinearResizer(unsigned src_w, unsigned src_h, unsigned dst_w, unsigned dst_h,
                                 unsigned num_threads, ResizeFilter filter)
    : src_w_(src_w), src_h_(src_h), dst_w_(dst_w), dst_h_(dst_h),
      threads_(std::max(1u, std::min(num_threads, std::max(1u, dst_h)))),
      filter_(filter) {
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
    auto build_plan = [](unsigned src_n, unsigned dst_n, ResizeFilter f) {
        AxisPlan plan;
        plan.spans.resize(dst_n);
        const double scale = double(src_n) / double(dst_n);
        std::vector<uint32_t> tmp_idx;
        std::vector<double> tmp_w;
        std::vector<int16_t> tmp_q;
        for (unsigned i = 0; i < dst_n; ++i) {
            tmp_idx.clear();
            tmp_w.clear();
            if (f == ResizeFilter::Area && src_n > dst_n) {
                const double x0 = double(i) * scale;
                const double x1 = double(i + 1) * scale;
                const unsigned k0 = static_cast<unsigned>(std::floor(x0));
                const unsigned raw_k1 = static_cast<unsigned>(std::ceil(x1));
                const unsigned k1 = std::min(src_n - 1u, raw_k1 > 0 ? raw_k1 - 1u : 0u);
                for (unsigned k = k0; k <= std::max(k0, k1); ++k) {
                    const double lo = std::max(x0, double(k));
                    const double hi = std::min(x1, double(k + 1));
                    const double overlap = hi - lo;
                    if (overlap > 1e-12) {
                        tmp_idx.push_back(k);
                        tmp_w.push_back(overlap / scale);
                    }
                }
                if (tmp_idx.empty()) {
                    tmp_idx.push_back(std::min(k0, src_n - 1u));
                    tmp_w.push_back(1.0);
                }
                quantize_nonneg_q12(tmp_w, tmp_q);
            } else if (f == ResizeFilter::Bicubic) {
                double coord = (double(i) + 0.5) * scale - 0.5;
                if (coord < 0.0) coord = 0.0;
                const double max_coord = double(src_n - 1);
                if (coord > max_coord) coord = max_coord;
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
                // Q12 bilinear fallback (e.g., Area filter used on an upscaling axis).
                double coord = (double(i) + 0.5) * scale - 0.5;
                if (coord < 0.0) coord = 0.0;
                const double max_coord = double(src_n - 1);
                if (coord > max_coord) coord = max_coord;
                const auto i0 = static_cast<unsigned>(std::floor(coord));
                const unsigned i1 = std::min(i0 + 1u, src_n - 1u);
                const double f1 = coord - double(i0);
                if (i0 == i1) {
                    tmp_idx.push_back(i0);
                    tmp_q.assign(1, int16_t(4096));
                } else {
                    const int q1 = std::clamp(static_cast<int>(std::llround(f1 * 4096.0)), 0, 4096);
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

    if (filter_ == ResizeFilter::Bilinear) {
        x_taps_ = build_axis(src_w_, dst_w_);
        y_taps_ = build_axis(src_h_, dst_h_);
    } else {
        x_plan_ = build_plan(src_w_, dst_w_, filter_);
        y_plan_ = build_plan(src_h_, dst_h_, filter_);
    }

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

    if (filter_ != ResizeFilter::Bilinear) {
        const unsigned src_w = src_w_;
        const unsigned dst_w = dst_w_;
        const TapSpan* xspans = x_plan_.spans.data();
        const uint32_t* xidx = x_plan_.indices.data();
        const int16_t* xw = x_plan_.weights.data();
        const TapSpan* yspans = y_plan_.spans.data();
        const uint32_t* yidx = y_plan_.indices.data();
        const int16_t* yw = y_plan_.weights.data();
        const uint32_t cache_slots = std::max<uint32_t>(4u, y_plan_.max_taps + 2u);
        const std::size_t row_channels = std::size_t(dst_w) * 3;

        dispatch([=](unsigned y_begin, unsigned y_end) {
            auto& cache = thread_multi_cache();
            cache.prepare(cache_slots, row_channels);
            thread_local std::vector<int64_t> acc;
            if (acc.size() < row_channels) acc.resize(row_channels);

            auto get_horiz_row = [&](uint32_t sy) -> const int32_t* {
                const uint32_t slot = sy % cache_slots;
                int32_t* out = cache.row_ptr(slot);
                if (cache.tags[slot] != static_cast<int>(sy)) {
                    const uint8_t* srow = src_rgb24 + std::size_t(sy) * src_w * 3;
                    for (unsigned x = 0; x < dst_w; ++x) {
                        const TapSpan sp = xspans[x];
                        int32_t r = 0, g = 0, b = 0;
                        for (uint16_t k = 0; k < sp.count; ++k) {
                            const uint8_t* c = srow + std::size_t(xidx[sp.offset + k]) * 3;
                            const int32_t w = xw[sp.offset + k];
                            r += int32_t(c[0]) * w;
                            g += int32_t(c[1]) * w;
                            b += int32_t(c[2]) * w;
                        }
                        out[3 * x + 0] = r;
                        out[3 * x + 1] = g;
                        out[3 * x + 2] = b;
                    }
                    cache.tags[slot] = static_cast<int>(sy);
                }
                return out;
            };

            for (unsigned y = y_begin; y < y_end; ++y) {
                const TapSpan ysp = yspans[y];
                std::fill_n(acc.data(), row_channels, int64_t(0));
                for (uint16_t k = 0; k < ysp.count; ++k) {
                    const int32_t* hrow = get_horiz_row(yidx[ysp.offset + k]);
                    const int64_t wy = yw[ysp.offset + k];
                    for (std::size_t i = 0; i < row_channels; ++i) {
                        acc[i] += int64_t(hrow[i]) * wy;
                    }
                }
                uint32_t* drow = dst_xrgb32 + std::size_t(y) * dst_w;
                for (unsigned x = 0; x < dst_w; ++x) {
                    const uint32_t r = round_q24_u8(acc[3 * x + 0]);
                    const uint32_t g = round_q24_u8(acc[3 * x + 1]);
                    const uint32_t b = round_q24_u8(acc[3 * x + 2]);
                    drow[x] = r | (g << 8) | (b << 16);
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

    if (filter_ != ResizeFilter::Bilinear) {
        const unsigned src_w = src_w_;
        const unsigned dst_w = dst_w_;
        const TapSpan* xspans = x_plan_.spans.data();
        const uint32_t* xidx = x_plan_.indices.data();
        const int16_t* xw = x_plan_.weights.data();
        const TapSpan* yspans = y_plan_.spans.data();
        const uint32_t* yidx = y_plan_.indices.data();
        const int16_t* yw = y_plan_.weights.data();
        const uint32_t cache_slots = std::max<uint32_t>(4u, y_plan_.max_taps + 2u);
        const std::size_t row_channels = std::size_t(dst_w) * 3;

        dispatch([=](unsigned y_begin, unsigned y_end) {
            auto& cache = thread_multi_cache();
            cache.prepare(cache_slots, row_channels);
            thread_local std::vector<int64_t> acc;
            if (acc.size() < row_channels) acc.resize(row_channels);

            auto get_horiz_row = [&](uint32_t sy) -> const int32_t* {
                const uint32_t slot = sy % cache_slots;
                int32_t* out = cache.row_ptr(slot);
                if (cache.tags[slot] != static_cast<int>(sy)) {
                    const uint32_t* srow = src_xrgb32 + std::size_t(sy) * src_w;
                    for (unsigned x = 0; x < dst_w; ++x) {
                        const TapSpan sp = xspans[x];
                        int32_t r = 0, g = 0, b = 0;
                        for (uint16_t k = 0; k < sp.count; ++k) {
                            const uint32_t px = srow[xidx[sp.offset + k]];
                            const int32_t w = xw[sp.offset + k];
                            r += int32_t(px & 255u) * w;
                            g += int32_t((px >> 8) & 255u) * w;
                            b += int32_t((px >> 16) & 255u) * w;
                        }
                        out[3 * x + 0] = r;
                        out[3 * x + 1] = g;
                        out[3 * x + 2] = b;
                    }
                    cache.tags[slot] = static_cast<int>(sy);
                }
                return out;
            };

            for (unsigned y = y_begin; y < y_end; ++y) {
                const TapSpan ysp = yspans[y];
                std::fill_n(acc.data(), row_channels, int64_t(0));
                for (uint16_t k = 0; k < ysp.count; ++k) {
                    const int32_t* hrow = get_horiz_row(yidx[ysp.offset + k]);
                    const int64_t wy = yw[ysp.offset + k];
                    for (std::size_t i = 0; i < row_channels; ++i) {
                        acc[i] += int64_t(hrow[i]) * wy;
                    }
                }
                uint8_t* drow = dst_rgb24 + std::size_t(y) * row_channels;
                for (std::size_t i = 0; i < row_channels; ++i) {
                    drow[i] = round_q24_u8(acc[i]);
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
