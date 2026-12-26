#pragma once
#include "bilinear_resize.h"
#include "flow_upscale.h"
#include "frame_io.h"
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace fiaccel {

template <class T>
class BoundedQueue {
    std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::deque<T> queue_;
    std::size_t capacity_;
    bool closed_ = false;
    bool aborted_ = false;

public:
    explicit BoundedQueue(std::size_t capacity) : capacity_(capacity) {}

    bool push(T value) {
        std::unique_lock<std::mutex> lock(mutex_);
        not_full_.wait(lock, [&] { return queue_.size() < capacity_ || closed_ || aborted_; });
        if (closed_ || aborted_) return false;
        queue_.push_back(std::move(value));
        not_empty_.notify_one();
        return true;
    }

    bool pop(T& out) {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] { return !queue_.empty() || closed_ || aborted_; });
        if (aborted_ || (queue_.empty() && closed_)) return false;
        out = std::move(queue_.front());
        queue_.pop_front();
        not_full_.notify_one();
        return true;
    }

    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    void abort() {
        std::lock_guard<std::mutex> lock(mutex_);
        aborted_ = true;
        closed_ = true;
        not_empty_.notify_all();
        not_full_.notify_all();
    }
};

// 3-stage bounded-memory asynchronous video pipeline:
//   Stage 1 (thread): Raw RGB24 input + bilinear downscale to kernel resolution.
//   Stage 2 (caller): Ordered XRT FPGA commands (FMR order strictly preserved).
//   Stage 3 (thread): Bilinear upscale of midpoint + raw RGB24 output (originals untouched).
template <class Device, class Observe>
StreamCounts interpolate_scaled_stream_pipelined(
    RawRgb24Reader& input,
    RawRgb24Writer& output,
    Device& device,
    unsigned io_width,
    unsigned io_height,
    unsigned kernel_width,
    unsigned kernel_height,
    unsigned resize_threads,
    Observe observe,
    bool strict = false,
    ResizeFilter downscale_filter = ResizeFilter::Bilinear,
    ResizeFilter upscale_filter = ResizeFilter::Bilinear) {
    constexpr std::size_t Slots = 4;
    const std::size_t io_bytes = std::size_t(io_width) * io_height * 3;
    const std::size_t kernel_pixels = std::size_t(kernel_width) * kernel_height;
    if (input.frame_bytes() != io_bytes || output.frame_bytes() != io_bytes) {
        throw std::runtime_error("I/O reader/writer byte size mismatch");
    }

    struct IngressSlot {
        std::vector<uint8_t> orig_rgb24;
        std::vector<uint32_t> kernel_in;
    };
    struct EgressSlot {
        bool has_midpoint = false;
        std::vector<uint32_t> midpoint_1k;
        std::vector<uint8_t> orig_rgb24;
    };

    std::vector<IngressSlot> ingress_pool(Slots);
    std::vector<EgressSlot> egress_pool(Slots);
    BoundedQueue<std::size_t> ingress_free(Slots);
    BoundedQueue<std::size_t> ingress_ready(Slots);
    BoundedQueue<std::size_t> egress_free(Slots);
    BoundedQueue<std::size_t> egress_ready(Slots);

    for (std::size_t i = 0; i < Slots; ++i) {
        ingress_pool[i].orig_rgb24.resize(io_bytes);
        ingress_pool[i].kernel_in.resize(kernel_pixels);
        egress_pool[i].midpoint_1k.resize(kernel_pixels);
        egress_pool[i].orig_rgb24.resize(io_bytes);
        ingress_free.push(i);
        egress_free.push(i);
    }

    std::mutex error_mutex;
    std::exception_ptr first_error;
    auto record_error = [&](std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!first_error) first_error = std::move(error);
        ingress_free.abort();
        ingress_ready.abort();
        egress_free.abort();
        egress_ready.abort();
    };

    BilinearResizer downscaler(io_width, io_height, kernel_width, kernel_height, resize_threads, downscale_filter);
    BilinearResizer upscaler(kernel_width, kernel_height, io_width, io_height, resize_threads, upscale_filter);

    std::thread ingress_thread([&] {
        try {
            while (true) {
                std::size_t slot_id = 0;
                if (!ingress_free.pop(slot_id)) break;
                auto& slot = ingress_pool[slot_id];
                if (!input.read_raw(slot.orig_rgb24.data())) {
                    ingress_free.push(slot_id);
                    break;
                }
                downscaler.downscale_rgb24_to_xrgb32(slot.orig_rgb24.data(), slot.kernel_in.data());
                if (!ingress_ready.push(slot_id)) break;
            }
            ingress_ready.close();
        } catch (...) {
            record_error(std::current_exception());
        }
    });

    uint64_t egress_output_frames = 0;
    std::thread egress_thread([&] {
        try {
            std::vector<uint8_t> upscaled_rgb24(io_bytes);
            std::vector<uint8_t> last_orig_rgb24(io_bytes);
            bool has_any = false;
            std::size_t slot_id = 0;
            while (egress_ready.pop(slot_id)) {
                auto& slot = egress_pool[slot_id];
                if (slot.has_midpoint) {
                    upscaler.upscale_xrgb32_to_rgb24(slot.midpoint_1k.data(), upscaled_rgb24.data());
                    output.write_raw(upscaled_rgb24.data());
                    ++egress_output_frames;
                }
                output.write_raw(slot.orig_rgb24.data());
                ++egress_output_frames;
                last_orig_rgb24.swap(slot.orig_rgb24);
                has_any = true;
                if (!egress_free.push(slot_id)) break;
            }
            if (has_any) {
                bool aborted = false;
                {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    aborted = static_cast<bool>(first_error);
                }
                if (!aborted) {
                    output.write_raw(last_orig_rgb24.data());
                    ++egress_output_frames;
                }
            }
            output.flush();
        } catch (...) {
            record_error(std::current_exception());
        }
    });

    StreamCounts counts{};
    try {
        std::size_t cur_in = 0;
        if (!ingress_ready.pop(cur_in)) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!first_error) throw std::runtime_error("Input video contains no complete frames");
        } else {
            device.warmup_ptr(ingress_pool[cur_in].kernel_in.data(), kernel_pixels);
            std::size_t out_id = 0;
            if (egress_free.pop(out_id)) {
                egress_pool[out_id].has_midpoint = false;
                egress_pool[out_id].orig_rgb24.swap(ingress_pool[cur_in].orig_rgb24);
                ingress_free.push(cur_in);
                egress_ready.push(out_id);
                counts.input_frames = 1;
            }

            if (ingress_ready.pop(cur_in)) {
                ++counts.input_frames;
                device.stage_frame_ptr(ingress_pool[cur_in].kernel_in.data(), kernel_pixels);
                device.start_interpolation("", strict);
                while (true) {
                    std::size_t next_in = 0;
                    const bool more = ingress_ready.pop(next_in);
                    if (more) {
                        device.stage_frame_ptr(ingress_pool[next_in].kernel_in.data(), kernel_pixels);
                        ++counts.input_frames;
                    }
                    observe(device.finish_interpolation());
                    if (more) {
                        device.start_interpolation("", strict);
                    }
                    std::size_t mid_out = 0;
                    if (!egress_free.pop(mid_out)) {
                        if (more) ingress_free.push(next_in);
                        ingress_free.push(cur_in);
                        break;
                    }
                    device.read_output_ptr(egress_pool[mid_out].midpoint_1k.data(), kernel_pixels);
                    egress_pool[mid_out].has_midpoint = true;
                    egress_pool[mid_out].orig_rgb24.swap(ingress_pool[cur_in].orig_rgb24);
                    ingress_free.push(cur_in);
                    if (!egress_ready.push(mid_out)) {
                        if (more) ingress_free.push(next_in);
                        break;
                    }
                    ++counts.interpolated_frames;
                    if (!more) break;
                    cur_in = next_in;
                }
            }
        }
        egress_ready.close();
    } catch (...) {
        record_error(std::current_exception());
    }

    if (ingress_thread.joinable()) ingress_thread.join();
    if (egress_thread.joinable()) egress_thread.join();

    if (first_error) std::rethrow_exception(first_error);
    counts.output_frames = egress_output_frames;
    return counts;
}

// 3-stage bounded-memory asynchronous video pipeline for flow-upscale mode:
//   Stage 1 (thread): Raw RGB24 input + downscale to kernel resolution.
//   Stage 2 (caller): Ordered flow inference returning LR Q1.14 [flow_x, flow_y, mask].
//   Stage 3 (thread): Flow/mask upscale + HR warping of original prev/curr RGB24 frames.
template <class FlowDevice, class Observe>
StreamCounts interpolate_flow_upscaled_stream_pipelined(
    RawRgb24Reader& input,
    RawRgb24Writer& output,
    FlowDevice& device,
    unsigned io_width,
    unsigned io_height,
    unsigned kernel_width,
    unsigned kernel_height,
    unsigned resize_threads,
    Observe observe,
    bool strict = false,
    ResizeFilter downscale_filter = ResizeFilter::Bilinear,
    ResizeFilter upscale_filter = ResizeFilter::Bilinear,
    unsigned pixel_flow_scale = 0) {
    constexpr std::size_t Slots = 4;
    const std::size_t io_bytes = std::size_t(io_width) * io_height * 3;
    const std::size_t kernel_pixels = std::size_t(kernel_width) * kernel_height;
    const std::size_t flow_elems = kernel_pixels * 3;
    if (input.frame_bytes() != io_bytes || output.frame_bytes() != io_bytes) {
        throw std::runtime_error("I/O reader/writer byte size mismatch");
    }

    struct IngressSlot {
        std::vector<uint8_t> orig_rgb24;
        std::vector<uint32_t> kernel_in;
    };
    struct EgressSlot {
        bool has_midpoint = false;
        std::vector<int16_t> flow_lr;
        std::vector<uint8_t> orig_rgb24;
    };
    struct WriteSlot {
        bool has_midpoint = false;
        std::vector<uint8_t> midpoint_hr;
        std::vector<uint8_t> orig_rgb24;
    };

    std::vector<IngressSlot> ingress_pool(Slots);
    std::vector<EgressSlot> egress_pool(Slots);
    std::vector<WriteSlot> write_pool(Slots);
    BoundedQueue<std::size_t> ingress_free(Slots);
    BoundedQueue<std::size_t> ingress_ready(Slots);
    BoundedQueue<std::size_t> egress_free(Slots);
    BoundedQueue<std::size_t> egress_ready(Slots);
    BoundedQueue<std::size_t> write_free(Slots);
    BoundedQueue<std::size_t> write_ready(Slots);

    for (std::size_t i = 0; i < Slots; ++i) {
        ingress_pool[i].orig_rgb24.resize(io_bytes);
        ingress_pool[i].kernel_in.resize(kernel_pixels);
        egress_pool[i].flow_lr.resize(flow_elems);
        egress_pool[i].orig_rgb24.resize(io_bytes);
        write_pool[i].midpoint_hr.resize(io_bytes);
        write_pool[i].orig_rgb24.resize(io_bytes);
        ingress_free.push(i);
        egress_free.push(i);
        write_free.push(i);
    }

    std::mutex error_mutex;
    std::exception_ptr first_error;
    auto record_error = [&](std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (!first_error) first_error = std::move(error);
        ingress_free.abort();
        ingress_ready.abort();
        egress_free.abort();
        egress_ready.abort();
        write_free.abort();
        write_ready.abort();
    };

    BilinearResizer downscaler(io_width, io_height, kernel_width, kernel_height, resize_threads, downscale_filter);
    FlowUpscaleSynthesizer synthesizer(kernel_width, kernel_height, io_width, io_height, resize_threads, upscale_filter, pixel_flow_scale);

    std::thread ingress_thread([&] {
        try {
            while (true) {
                std::size_t slot_id = 0;
                if (!ingress_free.pop(slot_id)) break;
                auto& slot = ingress_pool[slot_id];
                if (!input.read_raw(slot.orig_rgb24.data())) {
                    ingress_free.push(slot_id);
                    break;
                }
                downscaler.downscale_rgb24_to_xrgb32(slot.orig_rgb24.data(), slot.kernel_in.data());
                if (!ingress_ready.push(slot_id)) break;
            }
            ingress_ready.close();
        } catch (...) {
            record_error(std::current_exception());
        }
    });

    // Stage 3: Dedicated CPU flow-upscale/warp thread (never stalls on pipe write()).
    std::thread warp_thread([&] {
        try {
            std::vector<uint8_t> last_orig_rgb24(io_bytes);
            std::size_t slot_id = 0;
            while (egress_ready.pop(slot_id)) {
                auto& slot = egress_pool[slot_id];
                std::size_t w_id = 0;
                if (!write_free.pop(w_id)) {
                    egress_free.push(slot_id);
                    break;
                }
                auto& wslot = write_pool[w_id];
                wslot.has_midpoint = slot.has_midpoint;
                if (slot.has_midpoint) {
                    synthesizer.synthesize_midpoint(
                        last_orig_rgb24.data(), slot.orig_rgb24.data(),
                        slot.flow_lr.data(), wslot.midpoint_hr.data());
                }
                std::copy_n(slot.orig_rgb24.data(), io_bytes, last_orig_rgb24.data());
                wslot.orig_rgb24.swap(slot.orig_rgb24);
                const bool pushed = write_ready.push(w_id);
                if (!egress_free.push(slot_id) || !pushed) break;
            }
            write_ready.close();
        } catch (...) {
            record_error(std::current_exception());
        }
    });

    // Stage 4: Dedicated raw RGB24 pipe writer thread (overlaps 12.4 MB writes with CPU warp and FPGA).
    uint64_t egress_output_frames = 0;
    std::thread writer_thread([&] {
        try {
            std::vector<uint8_t> last_written_orig(io_bytes);
            bool has_any = false;
            std::size_t w_id = 0;
            while (write_ready.pop(w_id)) {
                auto& wslot = write_pool[w_id];
                if (wslot.has_midpoint) {
                    output.write_raw(wslot.midpoint_hr.data());
                    ++egress_output_frames;
                }
                output.write_raw(wslot.orig_rgb24.data());
                ++egress_output_frames;
                last_written_orig.swap(wslot.orig_rgb24);
                has_any = true;
                if (!write_free.push(w_id)) break;
            }
            if (has_any) {
                bool aborted = false;
                {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    aborted = static_cast<bool>(first_error);
                }
                if (!aborted) {
                    output.write_raw(last_written_orig.data());
                    ++egress_output_frames;
                }
            }
            output.flush();
        } catch (...) {
            record_error(std::current_exception());
        }
    });

    StreamCounts counts{};
    try {
        std::size_t cur_in = 0;
        if (!ingress_ready.pop(cur_in)) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!first_error) throw std::runtime_error("Input video contains no complete frames");
        } else {
            device.warmup_ptr(ingress_pool[cur_in].kernel_in.data(), kernel_pixels);
            std::size_t out_id = 0;
            if (egress_free.pop(out_id)) {
                egress_pool[out_id].has_midpoint = false;
                egress_pool[out_id].orig_rgb24.swap(ingress_pool[cur_in].orig_rgb24);
                ingress_free.push(cur_in);
                egress_ready.push(out_id);
                counts.input_frames = 1;
            }

            if (ingress_ready.pop(cur_in)) {
                ++counts.input_frames;
                device.stage_frame_ptr(ingress_pool[cur_in].kernel_in.data(), kernel_pixels);
                device.start_interpolation("", strict);
                while (true) {
                    std::size_t next_in = 0;
                    const bool more = ingress_ready.pop(next_in);
                    if (more) {
                        device.stage_frame_ptr(ingress_pool[next_in].kernel_in.data(), kernel_pixels);
                        ++counts.input_frames;
                    }
                    observe(device.finish_interpolation());
                    if (more) {
                        device.start_interpolation("", strict);
                    }
                    std::size_t mid_out = 0;
                    if (!egress_free.pop(mid_out)) {
                        if (more) ingress_free.push(next_in);
                        ingress_free.push(cur_in);
                        break;
                    }
                    device.read_flow_ptr(egress_pool[mid_out].flow_lr.data(), flow_elems);
                    egress_pool[mid_out].has_midpoint = true;
                    egress_pool[mid_out].orig_rgb24.swap(ingress_pool[cur_in].orig_rgb24);
                    ingress_free.push(cur_in);
                    if (!egress_ready.push(mid_out)) {
                        if (more) ingress_free.push(next_in);
                        break;
                    }
                    ++counts.interpolated_frames;
                    if (!more) break;
                    cur_in = next_in;
                }
            }
        }
        egress_ready.close();
    } catch (...) {
        record_error(std::current_exception());
    }

    if (ingress_thread.joinable()) ingress_thread.join();
    if (warp_thread.joinable()) warp_thread.join();
    if (writer_thread.joinable()) writer_thread.join();

    if (first_error) std::rethrow_exception(first_error);
    counts.output_frames = egress_output_frames;
    return counts;
}

}  // namespace fiaccel
