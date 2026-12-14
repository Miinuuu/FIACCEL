#pragma once
#include "frame_io.h"
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/experimental/xrt_ip.h>
#include <array>
#include <chrono>
#include <iosfwd>

namespace fiaccel {
struct CommandStats {
    uint32_t cycles=0,writes=0,skips=0;
    double seconds=0;
};
struct InterpolatedFrame { Frame pixels;CommandStats stats; };

// One resident coefficient set, a persistent FMR cache and three recycled
// device image buffers serve the entire stream. No whole-video allocation.
class Accelerator {
    xrt::device device_;
    xrt::uuid uuid_;
    xrt::ip kernel_;
    std::array<xrt::bo,3> images_;
    std::array<xrt::bo,2> outputs_;
    xrt::bo cache_,descriptor_;
    std::array<uint32_t*,3> image_data_;
    std::array<void*,2> output_data_;
    uint64_t* descriptor_data_;
    std::ostream& log_;
    std::chrono::seconds timeout_;
    unsigned kernel_width_=Width,kernel_height_=Height;
    std::size_t pixels_=Pixels;
    unsigned feature_vectors_=FeatureVectors;
    bool flow_output_=false;
    bool pixel_flow_=false;
    uint32_t capabilities_=0;
    unsigned previous_=0,frame_number_=0;
    bool primed_=false;
    bool staged_=false,in_flight_=false,output_ready_=false;
    unsigned staged_slot_=0,running_output_=0,completed_output_=0;
    uint32_t writes_before_=0,skips_before_=0;
    std::chrono::steady_clock::time_point command_begin_;
    std::string command_label_;
    bool command_budget_=false;
    uint32_t cycle_limit_=CycleLimit;
    void begin_command(uint32_t mode,uint64_t pointer,const std::string& label,bool enforce_budget);
    CommandStats wait_command();
    CommandStats command(uint32_t mode,uint64_t pointer,const std::string& label,bool enforce_budget);
    void upload(unsigned slot,const Frame& frame);
    void upload_ptr(unsigned slot,const uint32_t* pixels,std::size_t count);
    void describe(unsigned current,unsigned previous,unsigned output);
    CommandStats process(unsigned current,unsigned previous,const std::string& label,bool enforce_budget);
public:
    explicit Accelerator(const std::string& xclbin,std::ostream& log,
                         unsigned kernel_width=Width,unsigned kernel_height=Height,
                         bool flow_output=false,bool pixel_flow=false);
    ~Accelerator();
    Accelerator(const Accelerator&)=delete;
    Accelerator& operator=(const Accelerator&)=delete;
    unsigned kernel_width() const noexcept {return kernel_width_;}
    unsigned kernel_height() const noexcept {return kernel_height_;}
    std::size_t pixels() const noexcept {return pixels_;}
    unsigned feature_vectors() const noexcept {return feature_vectors_;}
    bool flow_output() const noexcept {return flow_output_;}
    bool pixel_flow() const noexcept {return pixel_flow_;}
    uint32_t capabilities() const noexcept {return capabilities_;}
    void set_cycle_limit(uint32_t limit) noexcept {cycle_limit_=limit;}
    uint32_t cycle_limit() const noexcept {return cycle_limit_;}
    void configure(const std::vector<uint64_t>& records);
    void configuration_smoke(uint64_t record);
    CommandStats warmup(const Frame& first);
    CommandStats warmup_ptr(const uint32_t* pixels,std::size_t count);
    InterpolatedFrame interpolate(const Frame& current,const std::string& label="",bool enforce_budget=false);
    CommandStats interpolate_flow(const Frame& current,std::vector<int16_t>& flow_q14,
                                  const std::string& label="",bool enforce_budget=false);
    // Stage into the unused third input while the FPGA reads the other two.
    // Only one command runs at once: FMR representatives remain ordered.
    void stage_frame(const Frame& current);
    void stage_frame_ptr(const uint32_t* pixels,std::size_t count);
    void start_interpolation(const std::string& label="",bool enforce_budget=false);
    CommandStats finish_interpolation();
    // The next command may run in the other output BO during this readback.
    void read_output(Frame& pixels);
    void read_output_ptr(uint32_t* pixels,std::size_t count);
    void read_flow_ptr(int16_t* flow_q14,std::size_t count);
};
}
