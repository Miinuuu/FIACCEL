#include "bilinear_resize.h"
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

}  // namespace

int main() try {
    test_bilinear_accuracy();
    test_scaled_pipeline_correctness();
    test_fullhd_1k_throughput_benchmark();
    std::cout << "PASS bilinear accuracy, 3-stage scaled pipeline correctness, error handling and throughput\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
