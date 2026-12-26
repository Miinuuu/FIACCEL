#include "bilinear_resize.h"
#include "flow_upscale.h"
#include "scaled_video_pipeline.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace fiaccel;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void test_bilinear_accuracy() {
    // 1. Constant color must be bit-exact (0 error).
    {
        constexpr unsigned SW = 1920, SH = 1080, DW = 1024, DH = 576;
        std::vector<uint8_t> src(SW * SH * 3);
        for (std::size_t i = 0; i < SW * SH; ++i) {
            src[3 * i + 0] = 37;
            src[3 * i + 1] = 149;
            src[3 * i + 2] = 241;
        }
        std::vector<uint32_t> mid(DW * DH, 0);
        std::vector<uint8_t> out(SW * SH * 3, 0);
        BilinearResizer down(SW, SH, DW, DH, 4);
        BilinearResizer up(DW, DH, SW, SH, 4);
        down.downscale_rgb24_to_xrgb32(src.data(), mid.data());
        const uint32_t expected_px = 37u | (149u << 8) | (241u << 16);
        for (auto px : mid) require(px == expected_px, "Constant downscale mismatch");
        up.upscale_xrgb32_to_rgb24(mid.data(), out.data());
        require(out == src, "Constant upscale mismatch");
    }

    // 2. Identity resolution fast-path must be bit-exact.
    {
        constexpr unsigned W = 64, H = 32;
        std::vector<uint8_t> src(W * H * 3);
        for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>((i * 29 + 7) & 255);
        std::vector<uint32_t> mid(W * H, 0);
        std::vector<uint8_t> out(W * H * 3, 0);
        BilinearResizer down(W, H, W, H, 2);
        BilinearResizer up(W, H, W, H, 2);
        down.downscale_rgb24_to_xrgb32(src.data(), mid.data());
        up.upscale_xrgb32_to_rgb24(mid.data(), out.data());
        require(out == src, "Identity resize mismatch");
    }

    // 3. Linear gradient accuracy <= 1 LSB vs analytical float bilinear.
    {
        constexpr unsigned SW = 120, SH = 68, DW = 64, DH = 36;
        std::vector<uint8_t> src(SW * SH * 3);
        for (unsigned y = 0; y < SH; ++y) {
            for (unsigned x = 0; x < SW; ++x) {
                const std::size_t idx = (std::size_t(y) * SW + x) * 3;
                src[idx + 0] = static_cast<uint8_t>((x * 255) / (SW - 1));
                src[idx + 1] = static_cast<uint8_t>((y * 255) / (SH - 1));
                src[idx + 2] = static_cast<uint8_t>(((x + y) * 255) / (SW + SH - 2));
            }
        }
        std::vector<uint32_t> dst(DW * DH, 0);
        BilinearResizer down(SW, SH, DW, DH, 3);
        down.downscale_rgb24_to_xrgb32(src.data(), dst.data());
        for (unsigned y = 0; y < DH; ++y) {
            double sy = std::clamp((y + 0.5) * double(SH) / double(DH) - 0.5, 0.0, double(SH - 1));
            unsigned y0 = static_cast<unsigned>(std::floor(sy));
            unsigned y1 = std::min(y0 + 1, SH - 1);
            double fy = sy - y0;
            for (unsigned x = 0; x < DW; ++x) {
                double sx = std::clamp((x + 0.5) * double(SW) / double(DW) - 0.5, 0.0, double(SW - 1));
                unsigned x0 = static_cast<unsigned>(std::floor(sx));
                unsigned x1 = std::min(x0 + 1, SW - 1);
                double fx = sx - x0;
                const uint32_t actual = dst[y * DW + x];
                for (unsigned c = 0; c < 3; ++c) {
                    auto at = [&](unsigned px, unsigned py) {
                        return double(src[(std::size_t(py) * SW + px) * 3 + c]);
                    };
                    double ref = (1.0 - fy) * ((1.0 - fx) * at(x0, y0) + fx * at(x1, y0)) +
                                 fy * ((1.0 - fx) * at(x0, y1) + fx * at(x1, y1));
                    int got = static_cast<int>((actual >> (8 * c)) & 255u);
                    int diff = std::abs(got - static_cast<int>(std::llround(ref)));
                    require(diff <= 1, "Downscale gradient error > 1 LSB");
                }
            }
        }

        std::vector<uint8_t> up_out(SW * SH * 3, 0);
        BilinearResizer up(DW, DH, SW, SH, 3);
        up.upscale_xrgb32_to_rgb24(dst.data(), up_out.data());
        for (unsigned y = 0; y < SH; ++y) {
            double sy = std::clamp((y + 0.5) * double(DH) / double(SH) - 0.5, 0.0, double(DH - 1));
            unsigned y0 = static_cast<unsigned>(std::floor(sy));
            unsigned y1 = std::min(y0 + 1, DH - 1);
            double fy = sy - y0;
            for (unsigned x = 0; x < SW; ++x) {
                double sx = std::clamp((x + 0.5) * double(DW) / double(SW) - 0.5, 0.0, double(DW - 1));
                unsigned x0 = static_cast<unsigned>(std::floor(sx));
                unsigned x1 = std::min(x0 + 1, DW - 1);
                double fx = sx - x0;
                for (unsigned c = 0; c < 3; ++c) {
                    auto at = [&](unsigned px, unsigned py) {
                        return double((dst[std::size_t(py) * DW + px] >> (8 * c)) & 255u);
                    };
                    double ref = (1.0 - fy) * ((1.0 - fx) * at(x0, y0) + fx * at(x1, y0)) +
                                 fy * ((1.0 - fx) * at(x0, y1) + fx * at(x1, y1));
                    int got = static_cast<int>(up_out[(std::size_t(y) * SW + x) * 3 + c]);
                    int diff = std::abs(got - static_cast<int>(std::llround(ref)));
                    require(diff <= 1, "Upscale gradient error > 1 LSB");
                }
            }
        }
    }
}

struct MockScaledDevice {
    std::size_t pixels;
    std::vector<uint32_t> prev, staged, running_out, completed_out;
    bool running = false, staged_valid = false, ready = false;
    unsigned finished = 0;
    unsigned fail_on_frame = 0;
    std::chrono::microseconds sleep_us{0};

    explicit MockScaledDevice(std::size_t px)
        : pixels(px), prev(px), staged(px), running_out(px), completed_out(px) {}

    void warmup_ptr(const uint32_t* p, std::size_t count) {
        require(count == pixels, "Warmup pixel count mismatch");
        std::copy_n(p, count, prev.begin());
    }
    void stage_frame_ptr(const uint32_t* p, std::size_t count) {
        require(count == pixels && !staged_valid, "Stage error");
        std::copy_n(p, count, staged.begin());
        staged_valid = true;
    }
    void start_interpolation(const std::string&, bool) {
        require(staged_valid && !running, "Start error");
        if (fail_on_frame && finished + 1 == fail_on_frame) {
            throw std::runtime_error("Simulated FPGA error");
        }
        if (sleep_us.count() == 0) {
            for (std::size_t i = 0; i < pixels; ++i) {
                uint32_t a = prev[i], b = staged[i];
                uint32_t r = ((a & 255u) + (b & 255u)) / 2;
                uint32_t g = (((a >> 8) & 255u) + ((b >> 8) & 255u)) / 2;
                uint32_t bl = (((a >> 16) & 255u) + ((b >> 16) & 255u)) / 2;
                running_out[i] = r | (g << 8) | (bl << 16);
            }
        } else {
            running_out[0] = prev[0];
        }
        prev.swap(staged);
        staged_valid = false;
        running = true;
    }
    unsigned finish_interpolation() {
        require(running && !ready, "Finish error");
        if (sleep_us.count() > 0) std::this_thread::sleep_for(sleep_us);
        completed_out.swap(running_out);
        running = false;
        ready = true;
        return ++finished;
    }
    void read_output_ptr(uint32_t* p, std::size_t count) {
        require(ready && count == pixels, "Read output error");
        std::copy_n(completed_out.data(), count, p);
        ready = false;
    }
};

void test_scaled_pipeline_correctness() {
    constexpr unsigned IO_W = 48, IO_H = 24, K_W = 16, K_H = 8;
    constexpr std::size_t IO_BYTES = IO_W * IO_H * 3;

    for (unsigned n : {1u, 2u, 3u, 11u}) {
        std::string raw_in;
        raw_in.reserve(n * IO_BYTES);
        std::vector<std::vector<uint8_t>> originals(n, std::vector<uint8_t>(IO_BYTES));
        for (unsigned f = 0; f < n; ++f) {
            for (std::size_t i = 0; i < IO_W * IO_H; ++i) {
                // Constant color per frame (plus a unique marker on originals)
                originals[f][3 * i + 0] = static_cast<uint8_t>(f * 20);
                originals[f][3 * i + 1] = static_cast<uint8_t>((f * 20 + 2) & 255);
                originals[f][3 * i + 2] = static_cast<uint8_t>((f * 20 + 4) & 255);
            }
            // Add a high-frequency pixel in original frame to prove lossless passthrough.
            originals[f][0] = static_cast<uint8_t>(255 - f);
            raw_in.append(reinterpret_cast<const char*>(originals[f].data()), IO_BYTES);
        }

        std::istringstream in_stream(raw_in);
        std::ostringstream out_stream;
        RawRgb24Reader reader(in_stream, IO_BYTES);
        RawRgb24Writer writer(out_stream, IO_BYTES);
        MockScaledDevice device(K_W * K_H);
        unsigned observed = 0;
        const auto counts = interpolate_scaled_stream_pipelined(
            reader, writer, device, IO_W, IO_H, K_W, K_H, 2,
            [&](unsigned idx) { require(idx == ++observed, "Completion order mismatch"); });

        require(counts.input_frames == n, "input_frames mismatch");
        require(counts.interpolated_frames == n - 1, "interpolated_frames mismatch");
        require(counts.output_frames == 2 * n, "output_frames mismatch");
        require(observed == n - 1, "observed completions mismatch");

        const std::string out_bytes = out_stream.str();
        require(out_bytes.size() == 2 * n * IO_BYTES, "output byte size mismatch");

        // Verify original frames are bit-exact at positions 0, 2, 4, ..., 2*(n-1) and final hold 2*n-1.
        for (unsigned f = 0; f < n; ++f) {
            const std::size_t out_pos = (f == 0 ? 0 : 2 * f) * IO_BYTES;
            require(std::equal(originals[f].begin(), originals[f].end(),
                               reinterpret_cast<const uint8_t*>(out_bytes.data() + out_pos)),
                    "Original frame was altered at index " + std::to_string(f));
        }
        const std::size_t hold_pos = (2 * n - 1) * IO_BYTES;
        require(std::equal(originals[n - 1].begin(), originals[n - 1].end(),
                           reinterpret_cast<const uint8_t*>(out_bytes.data() + hold_pos)),
                "Final held frame mismatch");
    }

    // Error propagation tests (must throw cleanly without deadlock).
    for (const std::string& bad : {std::string(), std::string(17, 'x'), std::string(IO_BYTES + 5, 'y')}) {
        std::istringstream in_stream(bad);
        std::ostringstream out_stream;
        RawRgb24Reader reader(in_stream, IO_BYTES);
        RawRgb24Writer writer(out_stream, IO_BYTES);
        MockScaledDevice device(K_W * K_H);
        bool threw = false;
        try {
            interpolate_scaled_stream_pipelined(reader, writer, device, IO_W, IO_H, K_W, K_H, 2, [](unsigned) {});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "Invalid input did not throw");
    }

    // Device error mid-stream must propagate cleanly without deadlock.
    {
        std::string raw_in(5 * IO_BYTES, '\x40');
        std::istringstream in_stream(raw_in);
        std::ostringstream out_stream;
        RawRgb24Reader reader(in_stream, IO_BYTES);
        RawRgb24Writer writer(out_stream, IO_BYTES);
        MockScaledDevice device(K_W * K_H);
        device.fail_on_frame = 2;
        bool threw = false;
        try {
            interpolate_scaled_stream_pipelined(reader, writer, device, IO_W, IO_H, K_W, K_H, 2, [](unsigned) {});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "Mid-stream device fault did not propagate");
    }
}

void test_fullhd_1k_throughput_benchmark() {
    constexpr unsigned IO_W = 1920, IO_H = 1080, K_W = 1024, K_H = 576;
    constexpr std::size_t IO_BYTES = IO_W * IO_H * 3;
    constexpr unsigned PAIRS = 90;

    // Pure resizer benchmark (4 threads).
    std::vector<uint8_t> src(IO_BYTES, 128);
    std::vector<uint32_t> mid(K_W * K_H, 0x00808080u);
    std::vector<uint8_t> dst(IO_BYTES, 0);
    BilinearResizer down(IO_W, IO_H, K_W, K_H, 4);
    BilinearResizer up(K_W, K_H, IO_W, IO_H, 4);
    // Warmup
    down.downscale_rgb24_to_xrgb32(src.data(), mid.data());
    up.upscale_xrgb32_to_rgb24(mid.data(), dst.data());

    const auto t0 = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < PAIRS; ++i) {
        down.downscale_rgb24_to_xrgb32(src.data(), mid.data());
        up.upscale_xrgb32_to_rgb24(mid.data(), dst.data());
    }
    const double resize_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double resize_pairs_per_s = PAIRS / resize_s;
    std::cout << "BENCH bilinear_4t down+up pairs=" << PAIRS
              << " seconds=" << resize_s
              << " pairs_per_s=" << resize_pairs_per_s
              << " ms_per_pair=" << (resize_s * 1000.0 / PAIRS) << '\n';
#if !defined(__SANITIZE_ADDRESS__)
    require(resize_pairs_per_s >= 300.0, "4-thread bilinear down+up below 300 pairs/s");
#endif

    // 3-stage pipeline benchmark with 5.7ms simulated kernel time (1024x576 @ 300MHz).
    struct NullBuf : std::streambuf {
        std::streamsize xsputn(const char*, std::streamsize n) override { return n; }
        int_type overflow(int_type c) override { return c; }
    };
    struct RepeatingFrameBuf : std::streambuf {
        const uint8_t* frame;
        std::size_t frame_bytes;
        std::size_t remaining_frames;
        std::size_t pos = 0;
        RepeatingFrameBuf(const uint8_t* f, std::size_t bytes, std::size_t n)
            : frame(f), frame_bytes(bytes), remaining_frames(n) {}
        std::streamsize xsgetn(char* s, std::streamsize n) override {
            std::streamsize total = 0;
            while (total < n && remaining_frames > 0) {
                std::size_t chunk = std::min<std::size_t>(static_cast<std::size_t>(n - total), frame_bytes - pos);
                std::copy_n(frame + pos, chunk, reinterpret_cast<uint8_t*>(s + total));
                pos += chunk;
                total += static_cast<std::streamsize>(chunk);
                if (pos == frame_bytes) {
                    pos = 0;
                    --remaining_frames;
                }
            }
            return total;
        }
        int_type underflow() override { return traits_type::eof(); }
    };

    RepeatingFrameBuf in_buf(src.data(), IO_BYTES, PAIRS + 1);
    NullBuf out_buf;
    std::istream in_stream(&in_buf);
    std::ostream out_stream(&out_buf);
    RawRgb24Reader reader(in_stream, IO_BYTES);
    RawRgb24Writer writer(out_stream, IO_BYTES);
    MockScaledDevice device(K_W * K_H);
    device.sleep_us = std::chrono::microseconds(5700);

    const auto p0 = std::chrono::steady_clock::now();
    const auto counts = interpolate_scaled_stream_pipelined(
        reader, writer, device, IO_W, IO_H, K_W, K_H, 4, [](unsigned) {});
    const double pipe_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
    const double pipe_fps = counts.interpolated_frames / pipe_s;
    std::cout << "BENCH scaled_3stage_5.7ms_kernel pairs=" << counts.interpolated_frames
              << " seconds=" << pipe_s
              << " interpolated_fps=" << pipe_fps
              << " output_fps=" << (counts.output_frames / pipe_s) << '\n';
    require(counts.interpolated_frames == PAIRS && counts.output_frames == 2 * (PAIRS + 1), "Benchmark count mismatch");
#if !defined(__SANITIZE_ADDRESS__)
    require(pipe_fps >= 120.0, "3-stage pipeline with 5.7ms kernel fell below 120 interpolated fps");
#endif
}

void test_multifilter_accuracy() {
    // Parser validation.
    require(parse_resize_filter("bilinear") == ResizeFilter::Bilinear, "parse bilinear");
    require(parse_resize_filter("area") == ResizeFilter::Area, "parse area");
    require(parse_resize_filter("bicubic") == ResizeFilter::Bicubic, "parse bicubic");
    require(parse_scale_mode("rgb") == ScaleMode::Rgb, "parse rgb");
    require(parse_scale_mode("flow") == ScaleMode::Flow, "parse flow");
    {
        bool threw = false;
        try { parse_resize_filter("nearest"); } catch (const std::runtime_error&) { threw = true; }
        require(threw, "Invalid resize filter must throw");
        threw = false;
        try { parse_scale_mode("tile"); } catch (const std::runtime_error&) { threw = true; }
        require(threw, "Invalid scale mode must throw");
    }

    // 1. Area 4x downscale exact box average (anti-aliasing vs 2-tap bilinear).
    {
        constexpr unsigned SW = 64, SH = 48, DW = 16, DH = 12;
        std::vector<uint8_t> src(SW * SH * 3);
        // Alternating 1-pixel checkerboard inside each 4x4 block: exact mean is 127.5 -> 128.
        for (unsigned y = 0; y < SH; ++y) {
            for (unsigned x = 0; x < SW; ++x) {
                const uint8_t v = ((x + y) & 1u) ? 255 : 0;
                const std::size_t idx = (std::size_t(y) * SW + x) * 3;
                src[idx + 0] = v;
                src[idx + 1] = static_cast<uint8_t>((x * 255) / (SW - 1));
                src[idx + 2] = 73;
            }
        }
        std::vector<uint32_t> dst(DW * DH, 0);
        BilinearResizer area_down(SW, SH, DW, DH, 3, ResizeFilter::Area);
        area_down.downscale_rgb24_to_xrgb32(src.data(), dst.data());
        for (unsigned y = 0; y < DH; ++y) {
            for (unsigned x = 0; x < DW; ++x) {
                const uint32_t px = dst[y * DW + x];
                const int r = static_cast<int>(px & 255u);
                const int g = static_cast<int>((px >> 8) & 255u);
                const int b = static_cast<int>((px >> 16) & 255u);
                require(std::abs(r - 128) <= 1, "Area 4x checkerboard mean mismatch");
                double g_sum = 0.0;
                for (unsigned sy = y * 4; sy < (y + 1) * 4; ++sy)
                    for (unsigned sx = x * 4; sx < (x + 1) * 4; ++sx)
                        g_sum += double(src[(std::size_t(sy) * SW + sx) * 3 + 1]);
                require(std::abs(g - static_cast<int>(std::llround(g_sum / 16.0))) <= 1,
                        "Area 4x gradient box average mismatch");
                require(b == 73, "Area constant channel must be bit-exact");
            }
        }
    }

    // 2. Bicubic constant exactness, clamping on step edge, and analytical Catmull-Rom match.
    {
        constexpr unsigned SW = 24, SH = 16, DW = 48, DH = 32;
        std::vector<uint32_t> const_src(SW * SH, 19u | (127u << 8) | (233u << 16));
        std::vector<uint8_t> const_out(DW * DH * 3, 0);
        BilinearResizer bicubic_up(SW, SH, DW, DH, 2, ResizeFilter::Bicubic);
        bicubic_up.upscale_xrgb32_to_rgb24(const_src.data(), const_out.data());
        for (std::size_t i = 0; i < DW * DH; ++i) {
            require(const_out[3 * i + 0] == 19 && const_out[3 * i + 1] == 127 && const_out[3 * i + 2] == 233,
                    "Bicubic constant upscale must be bit-exact");
        }

        // High-contrast 0/255 step edge + smooth gradient.
        std::vector<uint32_t> step_src(SW * SH, 0);
        for (unsigned y = 0; y < SH; ++y) {
            for (unsigned x = 0; x < SW; ++x) {
                const uint32_t r = (x >= SW / 2) ? 255u : 0u;
                const uint32_t g = (x * 255u) / (SW - 1);
                const uint32_t b = (y * 255u) / (SH - 1);
                step_src[y * SW + x] = r | (g << 8) | (b << 16);
            }
        }
        std::vector<uint8_t> step_out(DW * DH * 3, 0);
        bicubic_up.upscale_xrgb32_to_rgb24(step_src.data(), step_out.data());

        auto cubic_weights = [](double t, double w[4]) {
            w[0] = ((-0.5 * t + 1.0) * t - 0.5) * t;
            w[1] = ((1.5 * t - 2.5) * t) * t + 1.0;
            w[2] = ((-1.5 * t + 2.0) * t + 0.5) * t;
            w[3] = ((0.5 * t - 0.5) * t) * t;
        };
        for (unsigned y = 0; y < DH; ++y) {
            const double sy = std::clamp((y + 0.5) * double(SH) / double(DH) - 0.5, 0.0, double(SH - 1));
            const int by = static_cast<int>(std::floor(sy));
            double wy[4];
            cubic_weights(sy - by, wy);
            for (unsigned x = 0; x < DW; ++x) {
                const double sx = std::clamp((x + 0.5) * double(SW) / double(DW) - 0.5, 0.0, double(SW - 1));
                const int bx = static_cast<int>(std::floor(sx));
                double wx[4];
                cubic_weights(sx - bx, wx);
                for (unsigned c = 0; c < 3; ++c) {
                    double ref = 0.0;
                    for (int my = 0; my < 4; ++my) {
                        const int py = std::clamp(by + my - 1, 0, int(SH - 1));
                        double row_v = 0.0;
                        for (int mx = 0; mx < 4; ++mx) {
                            const int px = std::clamp(bx + mx - 1, 0, int(SW - 1));
                            row_v += double((step_src[py * SW + px] >> (8 * c)) & 255u) * wx[mx];
                        }
                        ref += row_v * wy[my];
                    }
                    const int expected = static_cast<int>(std::llround(std::clamp(ref, 0.0, 255.0)));
                    const int got = static_cast<int>(step_out[(std::size_t(y) * DW + x) * 3 + c]);
                    require(std::abs(got - expected) <= 1, "Bicubic analytical mismatch > 1 LSB");
                }
            }
        }
    }
}

void scalar_rtl_synth_ref(const uint8_t* prev, const uint8_t* curr,
                          const int16_t* flow_q14, unsigned w, unsigned h,
                          uint8_t* out) {
    auto arshift8 = [](int64_t v) -> int64_t {
        return v >= 0 ? (v >> 8) : -(((-v) + 255) >> 8);
    };
    auto sample = [&](const uint8_t* img, int64_t xq, int64_t yq, uint64_t res[3]) {
        xq = std::clamp<int64_t>(xq, 0, int64_t(w - 1) * 256);
        yq = std::clamp<int64_t>(yq, 0, int64_t(h - 1) * 256);
        const unsigned x0 = static_cast<unsigned>(xq / 256);
        const unsigned y0 = static_cast<unsigned>(yq / 256);
        const uint64_t xf = static_cast<uint64_t>(xq % 256);
        const uint64_t yf = static_cast<uint64_t>(yq % 256);
        const unsigned x1 = std::min(x0 + 1u, w - 1u);
        const unsigned y1 = std::min(y0 + 1u, h - 1u);
        for (int c = 0; c < 3; ++c) {
            res[c] = uint64_t(img[(y0 * w + x0) * 3 + c]) * (256 - xf) * (256 - yf) +
                     uint64_t(img[(y0 * w + x1) * 3 + c]) * xf * (256 - yf) +
                     uint64_t(img[(y1 * w + x0) * 3 + c]) * (256 - xf) * yf +
                     uint64_t(img[(y1 * w + x1) * 3 + c]) * xf * yf;
        }
    };
    for (unsigned y = 0; y < h; ++y) {
        for (unsigned x = 0; x < w; ++x) {
            const std::size_t idx = (std::size_t(y) * w + x) * 3;
            const int32_t dx = std::clamp<int32_t>(flow_q14[idx + 0], -16384, 16384);
            const int32_t dy = std::clamp<int32_t>(flow_q14[idx + 1], -16384, 16384);
            const int32_t mask = std::clamp<int32_t>(flow_q14[idx + 2], -16384, 16384);
            const int64_t sx = arshift8(int64_t(dx) * int64_t(w - 1));
            const int64_t sy = arshift8(int64_t(dy) * int64_t(h - 1));
            uint64_t a[3], b[3];
            sample(prev, int64_t(x) * 256 - sx, int64_t(y) * 256 - sy, a);
            sample(curr, int64_t(x) * 256 + sx, int64_t(y) * 256 + sy, b);
            const uint64_t alpha = static_cast<uint64_t>(16384 + mask);
            for (int c = 0; c < 3; ++c) {
                const uint64_t v = (a[c] * alpha + b[c] * (32768 - alpha) + (1ULL << 30)) >> 31;
                out[idx + c] = static_cast<uint8_t>(std::min<uint64_t>(255, v));
            }
        }
    }
}

void test_flow_upscale_synthesizer() {
    // 1. Native resolution identity must be BIT-EXACT vs scalar RTL integer synthesis.
    {
        constexpr unsigned W = 32, H = 24;
        std::vector<uint8_t> prev(W * H * 3), curr(W * H * 3), actual(W * H * 3), expected(W * H * 3);
        std::vector<int16_t> flow(W * H * 3);
        for (unsigned y = 0; y < H; ++y) {
            for (unsigned x = 0; x < W; ++x) {
                const std::size_t idx = (std::size_t(y) * W + x) * 3;
                prev[idx + 0] = static_cast<uint8_t>((x * 13 + y * 7) & 255);
                prev[idx + 1] = static_cast<uint8_t>((x * 5 + y * 19 + 41) & 255);
                prev[idx + 2] = static_cast<uint8_t>((x * 23 + y * 3 + 11) & 255);
                curr[idx + 0] = static_cast<uint8_t>((x * 11 + y * 17 + 90) & 255);
                curr[idx + 1] = static_cast<uint8_t>((x * 29 + y * 2 + 5) & 255);
                curr[idx + 2] = static_cast<uint8_t>((x * 3 + y * 31 + 120) & 255);
                // Cover negative and positive edge cases including -1, -256, -257, +-16384.
                const int p = static_cast<int>(y * W + x);
                flow[idx + 0] = static_cast<int16_t>(((p * 997) % 32769) - 16384);
                flow[idx + 1] = static_cast<int16_t>(((p * 613 + 77) % 32769) - 16384);
                flow[idx + 2] = static_cast<int16_t>(((p * 401 + 19) % 32769) - 16384);
            }
        }
        flow[0] = -1; flow[1] = -256; flow[2] = -16384;
        flow[3] = -257; flow[4] = 16384; flow[5] = 16384;
        FlowUpscaleSynthesizer synth(W, H, W, H, 3, ResizeFilter::Bilinear);
        synth.synthesize_midpoint(prev.data(), curr.data(), flow.data(), actual.data());
        scalar_rtl_synth_ref(prev.data(), curr.data(), flow.data(), W, H, expected.data());
        require(actual == expected, "Native FlowUpscaleSynthesizer must match RTL synthesis bit-for-bit");
    }

    // 2. High-res texture preservation: flow-upscale preserves crisp HR stripes under 4x scale
    //    whereas RGB downscale+upscale blurs them away.
    {
        // Pick W = 129 so W - 1 = 128; dx = 1024 gives exact sx = (1024 * 128) >> 8 = 512 Q8 = 2.0 px.
        constexpr unsigned W = 129, H = 65, LR_W = 32, LR_H = 16;
        auto make_stripes = [&](int shift_x) {
            std::vector<uint8_t> img(W * H * 3, 0);
            for (unsigned y = 0; y < H; ++y) {
                for (unsigned x = 0; x < W; ++x) {
                    const int sx = static_cast<int>(x) - shift_x;
                    // 2-pixel-wide sharp vertical bars inside interior [16..112].
                    const uint8_t v = (sx >= 16 && sx < 112 && ((sx / 2) & 1)) ? 240 : 20;
                    const std::size_t idx = (std::size_t(y) * W + x) * 3;
                    img[idx + 0] = v;
                    img[idx + 1] = static_cast<uint8_t>(255 - v);
                    img[idx + 2] = v;
                }
            }
            return img;
        };
        const auto prev = make_stripes(0);
        const auto gt_mid = make_stripes(2);
        const auto curr = make_stripes(4);

        // Constant LR flow corresponding to +2px half-shift (prev sampled at x-2, curr at x+2).
        std::vector<int16_t> flow_lr(LR_W * LR_H * 3, 0);
        for (std::size_t i = 0; i < LR_W * LR_H; ++i) {
            flow_lr[3 * i + 0] = 1024;  // (1024 * 128) >> 8 = 512 Q8 = 2.0 px
            flow_lr[3 * i + 1] = 0;
            flow_lr[3 * i + 2] = 0;     // alpha = 0.5
        }

        for (ResizeFilter f : {ResizeFilter::Bilinear, ResizeFilter::Bicubic}) {
            std::vector<uint8_t> flow_mid(W * H * 3, 0);
            FlowUpscaleSynthesizer synth(LR_W, LR_H, W, H, 2, f);
            synth.synthesize_midpoint(prev.data(), curr.data(), flow_lr.data(), flow_mid.data());
            // Interior must match sharp HR ground-truth midpoint bit-for-bit!
            for (unsigned y = 4; y < H - 4; ++y) {
                for (unsigned x = 20; x < W - 20; ++x) {
                    const std::size_t idx = (std::size_t(y) * W + x) * 3;
                    for (int c = 0; c < 3; ++c) {
                        require(flow_mid[idx + c] == gt_mid[idx + c],
                                "Flow-upscale must recover sharp HR shifted texture");
                    }
                }
            }
        }

        // Pixel-fixed-scale flow mode (pixel_flow_scale = 255):
        // LR shift of +0.5px corresponds to dx_lr = round(0.5 * 256 / 255 * 256 / 255)? Wait:
        // scale_x = 255, rx = (W-1)/(LR_W-1) = 127/31, so dx_hr = round(dx_lr * rx).
        // For exact +2.0px HR half-shift (512 Q8): (dx_hr * 255) >> 8 == 512 => dx_hr = 514 => dx_lr = 125.
        {
            std::vector<int16_t> px_flow_lr(LR_W * LR_H * 3, 0);
            const double rx = double(W - 1) / double(LR_W - 1);
            const int16_t dx_lr = static_cast<int16_t>(std::llround(515.0 / rx));  // dx_hr = 516 -> (516*255)>>8 = 513..514 (~2px)
            for (std::size_t i = 0; i < LR_W * LR_H; ++i) {
                px_flow_lr[3 * i + 0] = dx_lr;
                px_flow_lr[3 * i + 1] = 0;
                px_flow_lr[3 * i + 2] = 0;
            }
            std::vector<uint8_t> px_mid(W * H * 3, 0);
            FlowUpscaleSynthesizer px_synth(LR_W, LR_H, W, H, 2, ResizeFilter::Bilinear, 255);
            px_synth.synthesize_midpoint(prev.data(), curr.data(), px_flow_lr.data(), px_mid.data());
            uint64_t px_l1 = 0;
            for (unsigned y = 4; y < H - 4; ++y) {
                for (unsigned x = 20; x < W - 20; ++x) {
                    const std::size_t idx = (std::size_t(y) * W + x) * 3;
                    px_l1 += static_cast<uint64_t>(std::abs(int(px_mid[idx]) - int(gt_mid[idx])));
                }
            }
            // Exact half-shift within 1/256th of a pixel -> near-zero L1 vs sharp GT.
            require(px_l1 < 5000, "Pixel-flow-scale=255 upscaler failed to track HR shifted stripes");
        }

        // Compare against RGB downscale -> exact GT LR -> upscale: 4x RGB scaling destroys 2px stripes.
        BilinearResizer down(W, H, LR_W, LR_H, 2, ResizeFilter::Area);
        BilinearResizer up(LR_W, LR_H, W, H, 2, ResizeFilter::Bilinear);
        std::vector<uint32_t> gt_lr(LR_W * LR_H, 0);
        std::vector<uint8_t> rgb_mid(W * H * 3, 0);
        down.downscale_rgb24_to_xrgb32(gt_mid.data(), gt_lr.data());
        up.upscale_xrgb32_to_rgb24(gt_lr.data(), rgb_mid.data());
        uint64_t rgb_l1 = 0;
        for (unsigned y = 4; y < H - 4; ++y) {
            for (unsigned x = 20; x < W - 20; ++x) {
                const std::size_t idx = (std::size_t(y) * W + x) * 3;
                rgb_l1 += static_cast<uint64_t>(std::abs(int(rgb_mid[idx]) - int(gt_mid[idx])));
            }
        }
        require(rgb_l1 > 100000, "Sanity check: 4x RGB roundtrip should noticeably blur 2px stripes");
    }

    // 3. Throughput print for 1080p flow-upscale synthesis (960x544 -> 1920x1080, 4 threads).
    {
        constexpr unsigned IO_W = 1920, IO_H = 1080, F_W = 960, F_H = 544;
        std::vector<uint8_t> prev(IO_W * IO_H * 3, 64), curr(IO_W * IO_H * 3, 192), out(IO_W * IO_H * 3, 0);
        std::vector<int16_t> flow(F_W * F_H * 3, 0);
        FlowUpscaleSynthesizer synth(F_W, F_H, IO_W, IO_H, 4, ResizeFilter::Bilinear);
        synth.synthesize_midpoint(prev.data(), curr.data(), flow.data(), out.data());
        constexpr unsigned ITERS = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < ITERS; ++i) {
            synth.synthesize_midpoint(prev.data(), curr.data(), flow.data(), out.data());
        }
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "BENCH flow_upscale_4t_1080p iters=" << ITERS
                  << " seconds=" << sec
                  << " fps=" << (ITERS / sec)
                  << " ms_per_frame=" << (sec * 1000.0 / ITERS) << '\n';
    }
}

struct MockFlowDevice {
    std::size_t pixels;
    std::vector<int16_t> running_flow, completed_flow;
    bool running = false, staged_valid = false, ready = false;
    unsigned finished = 0;
    unsigned fail_on_frame = 0;
    int16_t const_dx = 0, const_dy = 0, const_mask = 0;

    explicit MockFlowDevice(std::size_t px)
        : pixels(px), running_flow(px * 3, 0), completed_flow(px * 3, 0) {}

    void warmup_ptr(const uint32_t*, std::size_t count) {
        require(count == pixels, "Flow warmup pixel count mismatch");
    }
    void stage_frame_ptr(const uint32_t*, std::size_t count) {
        require(count == pixels && !staged_valid, "Flow stage error");
        staged_valid = true;
    }
    void start_interpolation(const std::string&, bool) {
        require(staged_valid && !running, "Flow start error");
        if (fail_on_frame && finished + 1 == fail_on_frame) {
            throw std::runtime_error("Simulated flow device error");
        }
        for (std::size_t i = 0; i < pixels; ++i) {
            running_flow[3 * i + 0] = const_dx;
            running_flow[3 * i + 1] = const_dy;
            running_flow[3 * i + 2] = const_mask;
        }
        staged_valid = false;
        running = true;
    }
    unsigned finish_interpolation() {
        require(running && !ready, "Flow finish error");
        completed_flow.swap(running_flow);
        running = false;
        ready = true;
        return ++finished;
    }
    void read_flow_ptr(int16_t* p, std::size_t count) {
        require(ready && count == pixels * 3, "Read flow error");
        std::copy_n(completed_flow.data(), count, p);
        ready = false;
    }
};

void test_flow_upscaled_3stage_pipeline() {
    constexpr unsigned IO_W = 48, IO_H = 24, K_W = 16, K_H = 8;
    constexpr std::size_t IO_BYTES = IO_W * IO_H * 3;

    // Verify both RGB (Area + Bicubic) and Flow-upscale (Area + Bilinear) 3-stage pipelines.
    {
        std::string raw_in;
        std::vector<std::vector<uint8_t>> originals(4, std::vector<uint8_t>(IO_BYTES));
        for (unsigned f = 0; f < 4; ++f) {
            for (std::size_t i = 0; i < IO_BYTES; ++i) originals[f][i] = static_cast<uint8_t>((f * 50 + (i % 13)) & 255);
            raw_in.append(reinterpret_cast<const char*>(originals[f].data()), IO_BYTES);
        }
        std::istringstream in_stream(raw_in);
        std::ostringstream out_stream;
        RawRgb24Reader reader(in_stream, IO_BYTES);
        RawRgb24Writer writer(out_stream, IO_BYTES);
        MockScaledDevice device(K_W * K_H);
        const auto counts = interpolate_scaled_stream_pipelined(
            reader, writer, device, IO_W, IO_H, K_W, K_H, 2, [](unsigned) {}, false,
            ResizeFilter::Area, ResizeFilter::Bicubic);
        require(counts.input_frames == 4 && counts.interpolated_frames == 3 && counts.output_frames == 8,
                "Area+Bicubic RGB scaled pipeline counts mismatch");
    }

    for (unsigned n : {1u, 2u, 3u, 9u}) {
        std::string raw_in;
        raw_in.reserve(n * IO_BYTES);
        std::vector<std::vector<uint8_t>> originals(n, std::vector<uint8_t>(IO_BYTES));
        for (unsigned f = 0; f < n; ++f) {
            for (std::size_t i = 0; i < IO_W * IO_H; ++i) {
                originals[f][3 * i + 0] = static_cast<uint8_t>((f * 30 + (i % 29)) & 255);
                originals[f][3 * i + 1] = static_cast<uint8_t>((f * 20 + 10) & 255);
                originals[f][3 * i + 2] = static_cast<uint8_t>((255 - f * 15) & 255);
            }
            raw_in.append(reinterpret_cast<const char*>(originals[f].data()), IO_BYTES);
        }

        std::istringstream in_stream(raw_in);
        std::ostringstream out_stream;
        RawRgb24Reader reader(in_stream, IO_BYTES);
        RawRgb24Writer writer(out_stream, IO_BYTES);
        MockFlowDevice device(K_W * K_H);
        device.const_dx = 0;
        device.const_dy = 0;
        device.const_mask = 0;  // zero flow, alpha=0.5 -> exact pixel midpoint of HR originals!
        unsigned observed = 0;
        const auto counts = interpolate_flow_upscaled_stream_pipelined(
            reader, writer, device, IO_W, IO_H, K_W, K_H, 2,
            [&](unsigned idx) { require(idx == ++observed, "Flow completion order mismatch"); },
            false, ResizeFilter::Area, ResizeFilter::Bilinear);

        require(counts.input_frames == n && counts.interpolated_frames == n - 1 && counts.output_frames == 2 * n,
                "Flow 3-stage pipeline counts mismatch");
        const std::string out_bytes = out_stream.str();
        require(out_bytes.size() == 2 * n * IO_BYTES, "Flow output size mismatch");

        // Verify original frames untouched and midpoints match exact HR blend.
        for (unsigned f = 0; f < n; ++f) {
            const std::size_t out_pos = (f == 0 ? 0 : 2 * f) * IO_BYTES;
            require(std::equal(originals[f].begin(), originals[f].end(),
                               reinterpret_cast<const uint8_t*>(out_bytes.data() + out_pos)),
                    "Flow pipeline altered original HR frame");
            if (f > 0) {
                const uint8_t* mid = reinterpret_cast<const uint8_t*>(out_bytes.data() + (2 * f - 1) * IO_BYTES);
                for (std::size_t b = 0; b < IO_BYTES; ++b) {
                    const uint8_t expected = static_cast<uint8_t>((int(originals[f - 1][b]) + int(originals[f][b]) + 1) / 2);
                    require(mid[b] == expected, "Flow pipeline zero-flow HR midpoint mismatch");
                }
            }
        }
    }

    // Mid-stream device fault propagation without deadlock.
    {
        std::string raw_in(5 * IO_BYTES, '\x33');
        std::istringstream in_stream(raw_in);
        std::ostringstream out_stream;
        RawRgb24Reader reader(in_stream, IO_BYTES);
        RawRgb24Writer writer(out_stream, IO_BYTES);
        MockFlowDevice device(K_W * K_H);
        device.fail_on_frame = 2;
        bool threw = false;
        try {
            interpolate_flow_upscaled_stream_pipelined(
                reader, writer, device, IO_W, IO_H, K_W, K_H, 2, [](unsigned) {});
        } catch (const std::runtime_error&) {
            threw = true;
        }
        require(threw, "Flow pipeline device fault did not propagate");
    }
}

}  // namespace

int main() try {
    test_bilinear_accuracy();
    test_multifilter_accuracy();
    test_flow_upscale_synthesizer();
    test_scaled_pipeline_correctness();
    test_flow_upscaled_3stage_pipeline();
    test_fullhd_1k_throughput_benchmark();
    std::cout << "PASS bilinear/area/bicubic accuracy, flow-upscale synthesizer, 3-stage RGB & flow pipelines and throughput\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
