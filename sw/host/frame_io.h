#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

namespace fiaccel {
#ifndef FIACCEL_KERNEL_W
#define FIACCEL_KERNEL_W 1920
#endif
#ifndef FIACCEL_KERNEL_H
#define FIACCEL_KERNEL_H 1080
#endif
static_assert(FIACCEL_KERNEL_W>=8 && FIACCEL_KERNEL_H>=8 &&
              (FIACCEL_KERNEL_W%8)==0 && (FIACCEL_KERNEL_H%8)==0,
              "Kernel dimensions must be multiples of 8");
inline constexpr unsigned Width=FIACCEL_KERNEL_W,Height=FIACCEL_KERNEL_H,Pixels=Width*Height;
inline constexpr unsigned FeatureVectors=Pixels/64;
inline constexpr uint32_t CycleLimit=(Width==1920 && Height==1080) ? 6220800u : 3333333u;
inline constexpr std::array<unsigned,12> WeightCounts={216,1152,4608,36864,36864,36864,36864,16384,18432,4608,1152,216};
using Frame=std::vector<uint32_t>;
std::vector<uint64_t> validation_config();
std::vector<uint64_t> load_config(const std::string& path);
void write_ppm(const std::string& path,const Frame& frame,unsigned width=Width,unsigned height=Height);

class Rgb24Reader {
    std::istream& stream_;
    std::vector<char> bytes_;
public:
    explicit Rgb24Reader(std::istream& stream,std::size_t pixels=Pixels);
    bool read(Frame& frame);
};
class Rgb24Writer {
    std::ostream& stream_;
    std::vector<char> bytes_;
public:
    explicit Rgb24Writer(std::ostream& stream,std::size_t pixels=Pixels);
    void write(const Frame& frame);
};
void try_enlarge_pipe(int fd,int bytes=1048576);
class RawRgb24Reader {
    int fd_=-1;
    std::istream* stream_=nullptr;
    std::size_t frame_bytes_;
public:
    explicit RawRgb24Reader(int fd,std::size_t frame_bytes);
    explicit RawRgb24Reader(std::istream& stream,std::size_t frame_bytes);
    std::size_t frame_bytes() const noexcept {return frame_bytes_;}
    bool read_raw(uint8_t* dst);
};
class RawRgb24Writer {
    int fd_=-1;
    std::ostream* stream_=nullptr;
    std::size_t frame_bytes_;
public:
    explicit RawRgb24Writer(int fd,std::size_t frame_bytes);
    explicit RawRgb24Writer(std::ostream& stream,std::size_t frame_bytes);
    std::size_t frame_bytes() const noexcept {return frame_bytes_;}
    void write_raw(const uint8_t* src);
    void flush();
};
struct StreamCounts { uint64_t input_frames=0,output_frames=0,interpolated_frames=0; };
// Emit F0, midpoint(F0,F1), F1, ... and hold the last frame once.
// N inputs produce 2N outputs at twice the input FPS, preserving duration.
StreamCounts interpolate_stream(Rgb24Reader& input,Rgb24Writer& output,
    const std::function<void(const Frame&)>& warmup,
    const std::function<Frame(const Frame&)>& interpolate);
}
