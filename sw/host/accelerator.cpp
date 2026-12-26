#include "accelerator.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <sstream>
#include <thread>

namespace fiaccel {
namespace {
unsigned validate_kernel_dim(unsigned value,unsigned limit,const char* name) {
    if(value<8 || value>limit || (value%8)!=0)
        throw std::runtime_error(std::string("Invalid kernel ")+name+" (must be multiple of 8 in [8.."+
                                 std::to_string(limit)+"]): "+std::to_string(value));
    return value;
}
}
Accelerator::Accelerator(const std::string& xclbin,std::ostream& log,
                         unsigned kernel_width,unsigned kernel_height,bool flow_output,bool pixel_flow):
    device_(0),uuid_(device_.load_xclbin(xclbin)),kernel_(device_,uuid_,"FIACCEL:{FIACCEL_1}"),
    images_{{xrt::bo(device_,std::size_t(validate_kernel_dim(kernel_width,Width,"width"))*validate_kernel_dim(kernel_height,Height,"height")*4,0),
             xrt::bo(device_,std::size_t(kernel_width)*kernel_height*4,0),
             xrt::bo(device_,std::size_t(kernel_width)*kernel_height*4,0)}},
    outputs_{{xrt::bo(device_,std::size_t(kernel_width)*kernel_height*(flow_output ? 6 : 4),0),
              xrt::bo(device_,std::size_t(kernel_width)*kernel_height*(flow_output ? 6 : 4),0)}},
    cache_(device_,(std::size_t(kernel_width)*kernel_height/64)*32,1),descriptor_(device_,32,0),
    log_(log),timeout_(std::getenv("FIACCEL_TIMEOUT_SECONDS") ? std::stoul(std::getenv("FIACCEL_TIMEOUT_SECONDS")) : 3600),
    kernel_width_(kernel_width),kernel_height_(kernel_height),
    pixels_(std::size_t(kernel_width)*kernel_height),
    feature_vectors_(static_cast<unsigned>(pixels_/64)),
    flow_output_(flow_output),pixel_flow_(pixel_flow),
    cycle_limit_((kernel_width==1920 && kernel_height==1080) ? 6220800u : 3333333u) {
    for(unsigned i=0;i<images_.size();++i)image_data_[i]=images_[i].map<uint32_t*>();
    for(unsigned i=0;i<outputs_.size();++i)output_data_[i]=outputs_[i].map<void*>();
    descriptor_data_=descriptor_.map<uint64_t*>();
    kernel_.write_register(0x18,uint32_t(cache_.address()));kernel_.write_register(0x1c,uint32_t(cache_.address()>>32));
    kernel_.write_register(0x3c,uint32_t(outputs_[0].address()));kernel_.write_register(0x40,uint32_t(outputs_[0].address()>>32));
    kernel_.write_register(0x48,kernel_width_);
    kernel_.write_register(0x4c,kernel_height_);
    if(!std::getenv("FIACCEL_SKIP_DIM_READBACK")) {
        const auto rb_w=kernel_.read_register(0x48);
        const auto rb_h=kernel_.read_register(0x4c);
        if(rb_w!=kernel_width_ || rb_h!=kernel_height_)
            throw std::runtime_error("AXI-Lite resolution register readback mismatch: expected "+
                std::to_string(kernel_width_)+"x"+std::to_string(kernel_height_)+", got "+
                std::to_string(rb_w)+"x"+std::to_string(rb_h));
        capabilities_=kernel_.read_register(0x50);
        if(flow_output_ && (capabilities_&1u)==0u)
            throw std::runtime_error("Loaded xclbin does not support HW flow-output mode (reg 0x50 bit 0 == 0); rebuild xclbin or use --scale-mode rgb");
        if(pixel_flow_ && (capabilities_&2u)==0u)
            throw std::runtime_error("Loaded xclbin does not support pixel-scale flow mode (reg 0x50 bit 1 == 0); rebuild xclbin");
    }
}
Accelerator::~Accelerator() {
    // Drain before releasing BOs if a stream I/O exception unwinds a command.
    if(in_flight_)try {wait_command();}catch(const std::exception&) {}
}
void Accelerator::begin_command(uint32_t mode,uint64_t pointer,const std::string& label,bool enforce_budget) {
    writes_before_=kernel_.read_register(0x34);skips_before_=kernel_.read_register(0x38);
    command_label_=label;command_budget_=enforce_budget;
    kernel_.write_register(0x10,mode);
    kernel_.write_register(0x24,uint32_t(pointer));kernel_.write_register(0x28,uint32_t(pointer>>32));
    command_begin_=std::chrono::steady_clock::now();
    kernel_.write_register(0,1);
}
CommandStats Accelerator::wait_command() {
    const auto& label=command_label_;
    unsigned polls=0;
    while(true) {
        const auto status=kernel_.read_register(0);
        if(status&2)break;
        // Check faults at roughly a 1 ms cadence while polling completion
        // with low wakeup latency. A fault must not wait for the full timeout.
        if(polls++%50==0 && kernel_.read_register(0x30)) {
            in_flight_=false;
            throw std::runtime_error(label+": RTL/AXI error");
        }
        if(std::chrono::steady_clock::now()-command_begin_>timeout_)throw std::runtime_error(label+": timeout");
        if(polls<=32)std::this_thread::sleep_for(std::chrono::microseconds(10));
        else std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    in_flight_=false;
    if(kernel_.read_register(0x30))throw std::runtime_error(label+": RTL/AXI error");
    CommandStats result;
    result.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-command_begin_).count();
    result.cycles=kernel_.read_register(0x44);
    result.writes=kernel_.read_register(0x34)-writes_before_;
    result.skips=kernel_.read_register(0x38)-skips_before_;
    std::ostringstream message;
    message<<label<<" completed in "<<result.seconds<<" s nominal_300MHz_wall_cycle_upper_bound="
        <<uint64_t(result.seconds*300000000.+1.)<<" kernel_cycles="<<result.cycles<<'\n';
    log_<<message.str()<<std::flush;
    if(!result.cycles)throw std::runtime_error(label+": missing hardware cycle readback");
    if(command_budget_ && result.cycles>cycle_limit_)
        throw std::runtime_error(label+": hardware exceeds "+std::to_string(cycle_limit_)+" cycles");
    return result;
}
CommandStats Accelerator::command(uint32_t mode,uint64_t pointer,const std::string& label,bool enforce_budget) {
    begin_command(mode,pointer,label,enforce_budget);
    return wait_command();
}
void Accelerator::configure(const std::vector<uint64_t>& records) {
    if(in_flight_ || staged_ || output_ready_)throw std::runtime_error("Cannot configure an active stream");
    if(records.empty() || records.size()>=0x80000000u)throw std::runtime_error("Invalid configuration size");
    if(!std::getenv("FIACCEL_SKIP_DIM_READBACK")) {
        bool has_norm=false,has_bias=false;
        for(auto rec:records) {
            const unsigned layer=(rec>>43)&15u,rtype=(rec>>8)&7u;
            if(layer>=12u)has_norm=true;
            if(rtype==1u || rtype==2u)has_bias=true;
        }
        if(has_norm && (capabilities_&4u)==0u)
            throw std::runtime_error("Config contains RMSNorm records (layer 12/13) but loaded xclbin lacks bit 2 in reg 0x50");
        if(has_bias && (capabilities_&8u)==0u)
            throw std::runtime_error("Config contains INT16 bias records (type 1/2) but loaded xclbin lacks bit 3 in reg 0x50");
    }
    auto config=xrt::bo(device_,records.size()*8,0);
    std::copy(records.begin(),records.end(),config.map<uint64_t*>());
    config.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    command(0x80000000u|uint32_t(records.size()),config.address(),"Weight configuration",false);
    primed_=false;previous_=0;frame_number_=0;
}
void Accelerator::configuration_smoke(uint64_t record) {
    auto config=xrt::bo(device_,32,0);config.map<uint64_t*>()[0]=record;
    config.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    command(0x80000001u,config.address(),"Single-record configuration smoke",false);
}
void Accelerator::upload_ptr(unsigned slot,const uint32_t* pixels,std::size_t count) {
    if(count!=pixels_)throw std::runtime_error("Kernel requires "+std::to_string(kernel_width_)+"x"+std::to_string(kernel_height_)+" RGB input");
    std::copy_n(pixels,count,image_data_[slot]);
    images_[slot].sync(XCL_BO_SYNC_BO_TO_DEVICE);
}
void Accelerator::upload(unsigned slot,const Frame& frame) {
    upload_ptr(slot,frame.data(),frame.size());
}
void Accelerator::describe(unsigned current,unsigned previous,unsigned output) {
    descriptor_data_[0]=images_[current].address();descriptor_data_[1]=images_[previous].address();
    descriptor_data_[2]=outputs_[output].address();descriptor_data_[3]=cache_.address();
    descriptor_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    kernel_.write_register(0x3c,uint32_t(outputs_[output].address()));
    kernel_.write_register(0x40,uint32_t(outputs_[output].address()>>32));
}
CommandStats Accelerator::process(unsigned current,unsigned previous,const std::string& label,bool enforce_budget) {
    describe(current,previous,0);
    return command(0,descriptor_.address(),label,enforce_budget);
}
CommandStats Accelerator::warmup_ptr(const uint32_t* pixels,std::size_t count) {
    if(primed_)throw std::runtime_error("Stream already primed");
    upload_ptr(previous_,pixels,count);
    auto stats=process(previous_,previous_,"Warm-up frame",false);
    if(stats.writes!=feature_vectors_ || stats.skips)throw std::runtime_error("Warm-up selective-transfer counts");
    primed_=true;return stats;
}
CommandStats Accelerator::warmup(const Frame& first) {
    return warmup_ptr(first.data(),first.size());
}
void Accelerator::stage_frame_ptr(const uint32_t* pixels,std::size_t count) {
    if(!primed_ || staged_)throw std::runtime_error("Cannot stage an unprimed or already staged frame");
    staged_slot_=(previous_+1)%images_.size();
    upload_ptr(staged_slot_,pixels,count);
    staged_=true;
}
void Accelerator::stage_frame(const Frame& current) {
    stage_frame_ptr(current.data(),current.size());
}
void Accelerator::start_interpolation(const std::string& label,bool enforce_budget) {
    if(!staged_ || in_flight_)throw std::runtime_error("Interpolation requires one staged frame and an idle kernel");
    // Preserve a completed output until its host readback has consumed it.
    running_output_=output_ready_ ? completed_output_^1 : frame_number_%outputs_.size();
    describe(staged_slot_,previous_,running_output_);
    ++frame_number_;
    const uint32_t mode=(pixel_flow_ ? 2u : 0u)|(flow_output_ ? 1u : 0u);
    begin_command(mode,descriptor_.address(),
                  label.empty() ? "Video frame "+std::to_string(frame_number_) : label,enforce_budget);
    previous_=staged_slot_;staged_=false;in_flight_=true;
}
CommandStats Accelerator::finish_interpolation() {
    if(!in_flight_ || output_ready_)throw std::runtime_error("No running frame or previous output not consumed");
    auto stats=wait_command();
    if(uint64_t(stats.writes)+stats.skips!=feature_vectors_)throw std::runtime_error("Per-frame selective-transfer accounting");
    completed_output_=running_output_;output_ready_=true;in_flight_=false;
    return stats;
}
void Accelerator::read_output_ptr(uint32_t* pixels,std::size_t count) {
    if(flow_output_)throw std::runtime_error("Accelerator is in flow-output mode; use read_flow_ptr");
    if(!output_ready_)throw std::runtime_error("No completed output to read");
    if(count!=pixels_)throw std::runtime_error("Output pixel count mismatch");
    outputs_[completed_output_].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::copy_n(reinterpret_cast<const uint32_t*>(output_data_[completed_output_]),pixels_,pixels);
    output_ready_=false;
}
void Accelerator::read_output(Frame& pixels) {
    pixels.resize(pixels_);
    read_output_ptr(pixels.data(),pixels.size());
}
void Accelerator::read_flow_ptr(int16_t* flow_q14,std::size_t count) {
    if(!flow_output_)throw std::runtime_error("Accelerator was not opened in flow-output mode");
    if(!output_ready_)throw std::runtime_error("No completed output to read");
    if(count!=pixels_*3)throw std::runtime_error("Output flow element count mismatch");
    outputs_[completed_output_].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::copy_n(reinterpret_cast<const int16_t*>(output_data_[completed_output_]),count,flow_q14);
    output_ready_=false;
}
InterpolatedFrame Accelerator::interpolate(const Frame& current,const std::string& label,bool enforce_budget) {
    stage_frame(current);start_interpolation(label,enforce_budget);
    auto stats=finish_interpolation();Frame pixels;read_output(pixels);
    return {std::move(pixels),stats};
}
CommandStats Accelerator::interpolate_flow(const Frame& current,std::vector<int16_t>& flow_q14,
                                           const std::string& label,bool enforce_budget) {
    stage_frame(current);start_interpolation(label,enforce_budget);
    auto stats=finish_interpolation();
    flow_q14.resize(pixels_*3);
    read_flow_ptr(flow_q14.data(),flow_q14.size());
    return stats;
}
}
