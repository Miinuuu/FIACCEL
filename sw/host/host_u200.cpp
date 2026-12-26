// U200 self-test and bounded-memory high-resolution RGB24 video streaming.
#include "accelerator.h"
#include "bilinear_resize.h"
#include "flow_upscale.h"
#include "golden_reference.h"
#include "raw_video_output.h"
#include "scaled_video_pipeline.h"
#include "video_pipeline.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {
using namespace fiaccel;
int self_test(const std::string& xclbin,const std::string& output,
              unsigned kernel_width,unsigned kernel_height,uint32_t cycle_budget=0) {
    const auto records=validation_config();
    Accelerator device(xclbin,std::cout,kernel_width,kernel_height);
    if(cycle_budget)device.set_cycle_limit(cycle_budget);
    if(std::getenv("FIACCEL_CONFIG_SMOKE")) {
        device.configuration_smoke(records.front());
        std::cout<<"PASS configuration/control/m00 AXI smoke only; frame processing not run\n";
        return 0;
    }
    const std::size_t kernel_pixels=device.pixels();
    const unsigned kernel_vectors=device.feature_vectors();
    device.configure(records);
    device.warmup(Frame(kernel_pixels,0x00dfefffu));
    auto first=device.interpolate(Frame(kernel_pixels,0x00808080u),"Interpolated frame",true);
    if(first.stats.writes!=kernel_vectors || first.stats.skips)throw std::runtime_error("Interpolated-frame selective-transfer counts");
    const auto mask=nonzero_reference(kernel_width,kernel_height);
    unsigned nonzero=0;
    for(std::size_t i=0;i<kernel_pixels;++i) {
        if(first.pixels[i]!=expected_rgb(mask[i]))throw std::runtime_error("Nonzero RGB mismatch at pixel "+std::to_string(i));
        nonzero+=mask[i]!=0;
    }
    if(!nonzero)throw std::runtime_error("Reference did not exercise nonzero arithmetic");
    write_ppm(output,first.pixels,kernel_width,kernel_height);
    auto second=device.interpolate(Frame(kernel_pixels,0x00808080u),"Retained-gray frame",true);
    if(second.stats.writes || second.stats.skips!=kernel_vectors)throw std::runtime_error("Retained-gray selective-transfer counts");
    for(auto pixel:second.pixels)if(pixel!=0x00808080u)throw std::runtime_error("Retained-gray RGB mismatch");
    std::cout<<"PASS U200 FIACCEL RGB pixels="<<kernel_pixels<<" output_bytes="<<kernel_pixels*4
             <<" frames_checked=2 nonzero_mask_pixels="<<nonzero<<'\n';
    return 0;
}
void parse_size(const std::string& spec,unsigned& width,unsigned& height,const char* flag) {
    const auto sep=spec.find('x');
    if(sep==std::string::npos || sep==0 || sep+1>=spec.size())
        throw std::runtime_error(std::string("Invalid ")+flag+" (expected WxH): "+spec);
    const unsigned long w=std::stoul(spec.substr(0,sep));
    const unsigned long h=std::stoul(spec.substr(sep+1));
    if(w==0 || h==0 || w>16384 || h>16384)
        throw std::runtime_error(std::string("Out-of-range ")+flag+": "+spec);
    width=static_cast<unsigned>(w);
    height=static_cast<unsigned>(h);
}
int video_stream(const std::string& xclbin,const std::string& config,bool strict,bool serial,
                 unsigned kernel_width,unsigned kernel_height,
                 unsigned io_width,unsigned io_height,unsigned resize_threads,uint32_t cycle_budget,
                 ScaleMode scale_mode,ResizeFilter downscale_filter,ResizeFilter upscale_filter,
                 bool pixel_flow) {
    if(upscale_filter==ResizeFilter::Area)
        throw std::runtime_error("--upscale-filter supports bilinear or bicubic (not area)");
    const bool flow_mode=(scale_mode==ScaleMode::Flow);
    if(flow_mode && (downscale_filter!=ResizeFilter::Bilinear || upscale_filter!=ResizeFilter::Bilinear))
        throw std::runtime_error("HW flow-output mode supports bilinear resampling only");
    RawVideoOutput video_output;
    // Validate every resident coefficient before touching the device.
    const auto records=load_config(config);
    Accelerator device(xclbin,std::cerr,kernel_width,kernel_height,flow_mode,pixel_flow);
    device.set_cycle_limit(cycle_budget);
    device.configure(records);
    const std::size_t kernel_pixels=device.pixels();
    uint32_t max_cycles=0;uint64_t over_budget=0;
    const auto begin=std::chrono::steady_clock::now();
    auto observe=[&](const CommandStats& stats) {
        max_cycles=std::max(max_cycles,stats.cycles);
        over_budget+=stats.cycles>cycle_budget;
    };
    const bool scaled=(io_width!=kernel_width || io_height!=kernel_height);
    StreamCounts counts{};
    const char* pipeline_mode="overlap";
    if(flow_mode) {
        const std::size_t io_bytes=std::size_t(io_width)*io_height*3;
        RawRgb24Reader input(STDIN_FILENO,io_bytes);
        RawRgb24Writer output(video_output.fd(),io_bytes);
        if(serial) {
            pipeline_mode="serial_flow_bilinear";
            BilinearResizer downscaler(io_width,io_height,kernel_width,kernel_height,resize_threads,ResizeFilter::Bilinear);
            FlowUpscaleSynthesizer synthesizer(kernel_width,kernel_height,io_width,io_height,resize_threads,ResizeFilter::Bilinear,pixel_flow ? 255u : 0u);
            std::vector<uint8_t> prev_orig(io_bytes),curr_orig(io_bytes),midpoint_hr(io_bytes);
            Frame kernel_in(kernel_pixels);
            std::vector<int16_t> flow_lr(kernel_pixels*3);
            if(!input.read_raw(prev_orig.data()))throw std::runtime_error("Input video contains no complete frames");
            downscaler.downscale_rgb24_to_xrgb32(prev_orig.data(),kernel_in.data());
            device.warmup(kernel_in);
            output.write_raw(prev_orig.data());
            counts={1,1,0};
            while(input.read_raw(curr_orig.data())) {
                downscaler.downscale_rgb24_to_xrgb32(curr_orig.data(),kernel_in.data());
                observe(device.interpolate_flow(kernel_in,flow_lr,"",strict));
                synthesizer.synthesize_midpoint(prev_orig.data(),curr_orig.data(),flow_lr.data(),midpoint_hr.data());
                output.write_raw(midpoint_hr.data());
                output.write_raw(curr_orig.data());
                prev_orig.swap(curr_orig);
                ++counts.input_frames;++counts.interpolated_frames;counts.output_frames+=2;
            }
            output.write_raw(prev_orig.data());++counts.output_frames;
            output.flush();
        } else {
            pipeline_mode="flow_bilinear_3stage";
            counts=interpolate_flow_upscaled_stream_pipelined(input,output,device,
                io_width,io_height,kernel_width,kernel_height,resize_threads,observe,strict,
                ResizeFilter::Bilinear,ResizeFilter::Bilinear,pixel_flow ? 255u : 0u);
        }
    } else if(serial) {
        pipeline_mode=scaled ? "serial_scaled" : "serial";
        if(!scaled) {
            Rgb24Reader input(std::cin,kernel_pixels);Rgb24Writer output(video_output.stream(),kernel_pixels);
            counts=interpolate_stream(input,output,
                [&](const Frame& first){device.warmup(first);},
                [&](const Frame& current){
                    auto result=device.interpolate(current,"",strict);
                    observe(result.stats);
                    return std::move(result.pixels);
                });
            video_output.stream().flush();
            if(!video_output.stream())throw std::runtime_error("Cannot flush RGB24 output");
        } else {
            const std::size_t io_bytes=std::size_t(io_width)*io_height*3;
            RawRgb24Reader input(STDIN_FILENO,io_bytes);
            RawRgb24Writer output(video_output.fd(),io_bytes);
            BilinearResizer downscaler(io_width,io_height,kernel_width,kernel_height,resize_threads,downscale_filter);
            BilinearResizer upscaler(kernel_width,kernel_height,io_width,io_height,resize_threads,upscale_filter);
            std::vector<uint8_t> orig(io_bytes),upscaled(io_bytes);
            Frame kernel_in(kernel_pixels);
            if(!input.read_raw(orig.data()))throw std::runtime_error("Input video contains no complete frames");
            downscaler.downscale_rgb24_to_xrgb32(orig.data(),kernel_in.data());
            device.warmup(kernel_in);
            output.write_raw(orig.data());
            counts={1,1,0};
            while(input.read_raw(orig.data())) {
                downscaler.downscale_rgb24_to_xrgb32(orig.data(),kernel_in.data());
                auto result=device.interpolate(kernel_in,"",strict);
                observe(result.stats);
                upscaler.upscale_xrgb32_to_rgb24(result.pixels.data(),upscaled.data());
                output.write_raw(upscaled.data());
                output.write_raw(orig.data());
                ++counts.input_frames;++counts.interpolated_frames;counts.output_frames+=2;
            }
            output.write_raw(orig.data());++counts.output_frames;
            output.flush();
        }
    } else if(scaled) {
        pipeline_mode="scaled_3stage";
        const std::size_t io_bytes=std::size_t(io_width)*io_height*3;
        RawRgb24Reader input(STDIN_FILENO,io_bytes);
        RawRgb24Writer output(video_output.fd(),io_bytes);
        counts=interpolate_scaled_stream_pipelined(input,output,device,
            io_width,io_height,kernel_width,kernel_height,resize_threads,observe,strict,
            downscale_filter,upscale_filter);
    } else {
        Rgb24Reader input(std::cin,kernel_pixels);Rgb24Writer output(video_output.stream(),kernel_pixels);
        counts=interpolate_stream_pipelined(input,output,device,observe,strict);
        video_output.stream().flush();
        if(!video_output.stream())throw std::runtime_error("Cannot flush RGB24 output");
    }
    const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    const double interp_fps=seconds>0.0 ? counts.interpolated_frames/seconds : 0.0;
    const double out_fps=seconds>0.0 ? counts.output_frames/seconds : 0.0;
    std::cerr<<"HOST_PROFILE pipeline="<<pipeline_mode
             <<" scale_mode="<<scale_mode_name(scale_mode)
             <<" downscale_filter="<<resize_filter_name(downscale_filter)
             <<" upscale_filter="<<resize_filter_name(upscale_filter)
             <<" kernel_width="<<kernel_width<<" kernel_height="<<kernel_height
             <<" io_width="<<io_width<<" io_height="<<io_height
             <<" stream_seconds="<<seconds
             <<" interpolated_fps="<<interp_fps
             <<" output_fps="<<out_fps<<'\n';
    std::cerr<<"VIDEO_SUMMARY input_frames="<<counts.input_frames<<" output_frames="<<counts.output_frames
             <<" interpolated_frames="<<counts.interpolated_frames
             <<" width="<<io_width<<" height="<<io_height
             <<" kernel_width="<<kernel_width<<" kernel_height="<<kernel_height
             <<" max_kernel_cycles="<<max_cycles<<" over_budget_frames="<<over_budget<<'\n';
    return 0;
}
}
int main(int argc,char** argv) try {
    std::ios::sync_with_stdio(false);std::cin.tie(nullptr);
    if(argc==5 && std::string(argv[1])=="--reference-only") {
        const auto mask=fiaccel::nonzero_reference(std::stoul(argv[2]),std::stoul(argv[3]));
        std::ofstream stream(argv[4],std::ios::binary);
        for(auto value:mask) {
            const uint32_t words[]={uint32_t(value),fiaccel::expected_rgb(value)};
            stream.write(reinterpret_cast<const char*>(words),sizeof(words));
        }
        if(!stream)throw std::runtime_error("Cannot write reference values");
        return 0;
    }
    if(argc>=3 && std::string(argv[2])=="--video-stream") {
        std::string weights;bool strict=false,serial=false,budget_set=false,pixel_flow=true;
        unsigned kernel_width=Width,kernel_height=Height;
        unsigned io_width=Width,io_height=Height,resize_threads=4;
        uint32_t cycle_budget=CycleLimit;
        ScaleMode scale_mode=ScaleMode::Flow;
        ResizeFilter downscale_filter=ResizeFilter::Bilinear;
        ResizeFilter upscale_filter=ResizeFilter::Bilinear;
        for(int i=3;i<argc;++i) {
            const std::string option=argv[i];
            if(option=="--weights" && i+1<argc)weights=argv[++i];
            else if(option=="--enforce-cycle-budget")strict=true;
            else if(option=="--serial")serial=true;
            else if(option=="--pixel-flow")pixel_flow=true;
            else if(option=="--no-pixel-flow")pixel_flow=false;
            else if(option=="--kernel-size" && i+1<argc)parse_size(argv[++i],kernel_width,kernel_height,"--kernel-size");
            else if(option=="--io-size" && i+1<argc)parse_size(argv[++i],io_width,io_height,"--io-size");
            else if(option=="--resize-threads" && i+1<argc)resize_threads=std::max(1ul,std::stoul(argv[++i]));
            else if(option=="--cycle-budget" && i+1<argc){cycle_budget=static_cast<uint32_t>(std::stoul(argv[++i]));budget_set=true;}
            else if(option=="--scale-mode" && i+1<argc)scale_mode=parse_scale_mode(argv[++i]);
            else if(option=="--downscale-filter" && i+1<argc)downscale_filter=parse_resize_filter(argv[++i]);
            else if(option=="--upscale-filter" && i+1<argc)upscale_filter=parse_resize_filter(argv[++i]);
            else throw std::runtime_error("Unknown video-stream option: "+option);
        }
        if(!budget_set)cycle_budget=(kernel_width==1920 && kernel_height==1080) ? 6220800u : 3333333u;
        if(weights.empty())throw std::runtime_error("Video mode requires --weights config.hex");
        return video_stream(argv[1],weights,strict,serial,kernel_width,kernel_height,
                            io_width,io_height,resize_threads,cycle_budget,
                            scale_mode,downscale_filter,upscale_filter,pixel_flow);
    }
    if(argc<2)throw std::runtime_error("Usage: host XCLBIN [output.ppm] [--kernel-size WxH] [--cycle-budget C] | host XCLBIN --video-stream --weights config.hex [--enforce-cycle-budget] [--serial] [--pixel-flow|--no-pixel-flow] [--kernel-size WxH] [--io-size WxH] [--resize-threads N] [--scale-mode flow|rgb] [--downscale-filter bilinear|area|bicubic] [--upscale-filter bilinear|bicubic] [--cycle-budget C]");
    std::string output="synthesized.ppm";
    unsigned kernel_width=Width,kernel_height=Height;
    uint32_t cycle_budget=0;
    bool output_set=false;
    for(int i=2;i<argc;++i) {
        const std::string arg=argv[i];
        if(arg=="--kernel-size" && i+1<argc)parse_size(argv[++i],kernel_width,kernel_height,"--kernel-size");
        else if(arg=="--cycle-budget" && i+1<argc)cycle_budget=static_cast<uint32_t>(std::stoul(argv[++i]));
        else if(!output_set && (arg.empty() || arg[0]!='-')){output=arg;output_set=true;}
        else throw std::runtime_error("Unknown self-test argument: "+arg);
    }
    return self_test(argv[1],output,kernel_width,kernel_height,cycle_budget);
} catch(const std::exception& error) {
    std::cerr<<"FAIL: "<<error.what()<<'\n';return 1;
}
