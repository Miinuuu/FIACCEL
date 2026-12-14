#include "frame_io.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <string_view>
#include <stdexcept>
#include <unistd.h>

namespace fiaccel {
std::vector<uint64_t> validation_config() {
    std::vector<uint64_t> records;
    for(unsigned layer=0;layer<WeightCounts.size();++layer) {
        for(unsigned address=0;address<WeightCounts[layer];++address)
            records.push_back((uint64_t(layer)<<43)|(uint64_t(address)<<11)|1);
        records.push_back((uint64_t(1)<<47)|(uint64_t(layer)<<43)|(layer<3 || layer==11 ? 0 : 8));
    }
    return records;
}
std::vector<uint64_t> load_config(const std::string& path) {
    static constexpr std::array<unsigned,12> OutChannels={8,16,32,64,64,64,64,64,32,16,8,3};
    static constexpr std::array<unsigned,2> NormChannels={32,64};
    std::ifstream input(path);
    if(!input)throw std::runtime_error("Cannot open coefficient config: "+path);
    std::array<std::vector<bool>,12> seen;
    std::array<std::vector<bool>,12> bias_lo_seen,bias_hi_seen;
    for(unsigned i=0;i<seen.size();++i) {
        seen[i].resize(WeightCounts[i]);
        bias_lo_seen[i].resize(OutChannels[i]);
        bias_hi_seen[i].resize(OutChannels[i]);
    }
    std::array<std::vector<bool>,2> norm_seen;
    for(unsigned i=0;i<norm_seen.size();++i)norm_seen[i].resize(NormChannels[i]);
    std::array<bool,12> shifts{};
    bool any_norm=false,any_bias=false;
    std::vector<uint64_t> records;
    records.reserve(std::accumulate(WeightCounts.begin(),WeightCounts.end(),std::size_t(12))+96+870);
    std::string line;
    while(std::getline(input,line)) {
        std::string_view word(line.data(),line.find('#')==std::string::npos ? line.size() : line.find('#'));
        const auto first=word.find_first_not_of(" \t\r\n\v\f");
        if(first==std::string_view::npos)continue;
        word.remove_prefix(first);
        const auto end=word.find_first_of(" \t\r\n\v\f");
        if(end!=std::string_view::npos) {
            if(word.find_first_not_of(" \t\r\n\v\f",end)!=std::string_view::npos)
                throw std::runtime_error("Expected one configuration word per line");
            word=word.substr(0,end);
        }
        if(word.front()=='+')word.remove_prefix(1);
        if(word.size()>=2 && word[0]=='0' && (word[1]=='x' || word[1]=='X'))word.remove_prefix(2);
        uint64_t record=0;
        const auto parsed=std::from_chars(word.data(),word.data()+word.size(),record,16);
        const unsigned rtype=(record>>8)&7u;
        if(parsed.ec!=std::errc{} || parsed.ptr!=word.data()+word.size() || record>>48 || rtype>2u)
            throw std::runtime_error("Invalid 48-bit configuration word");
        const unsigned layer=(record>>43)&15u,address=(record>>11)&0xffffffffu;
        const bool is_shift=(record&(uint64_t(1)<<47))!=0;
        if(layer>=14u)throw std::runtime_error("Invalid coefficient layer");
        if(is_shift) {
            if(layer>=12u || rtype!=0u || address!=0 || (record&255)>63 || shifts[layer])
                throw std::runtime_error("Invalid or duplicate quantization shift");
            shifts[layer]=true;
        } else if(layer>=12u) {
            if(rtype!=0u)throw std::runtime_error("Invalid record type for norm layer");
            const unsigned ni=layer-12u;
            if(address>=norm_seen[ni].size() || norm_seen[ni][address])
                throw std::runtime_error("Invalid or duplicate RMSNorm gamma address");
            norm_seen[ni][address]=true;
            any_norm=true;
        } else if(rtype==1u || rtype==2u) {
            auto& bseen=(rtype==1u) ? bias_lo_seen[layer] : bias_hi_seen[layer];
            if(address>=bseen.size() || bseen[address])
                throw std::runtime_error("Invalid or duplicate INT16 bias address");
            bseen[address]=true;
            any_bias=true;
        } else {
            if(address>=seen[layer].size() || seen[layer][address])
                throw std::runtime_error("Invalid or duplicate coefficient address");
            seen[layer][address]=true;
        }
        records.push_back(record);
    }
    if(input.bad())throw std::runtime_error("Cannot read coefficient config");
    for(unsigned i=0;i<seen.size();++i)
        if(!shifts[i] || std::find(seen[i].begin(),seen[i].end(),false)!=seen[i].end())
            throw std::runtime_error("Config must contain every INT8 coefficient and all 12 shifts");
    if(any_norm) {
        for(unsigned i=0;i<norm_seen.size();++i)
            if(std::find(norm_seen[i].begin(),norm_seen[i].end(),false)!=norm_seen[i].end())
                throw std::runtime_error("Incomplete RMSNorm gamma table (expected 32 enc_norm + 64 shrink_norm)");
    }
    if(any_bias) {
        for(unsigned i=0;i<12;++i) {
            if(std::find(bias_lo_seen[i].begin(),bias_lo_seen[i].end(),false)!=bias_lo_seen[i].end() ||
               std::find(bias_hi_seen[i].begin(),bias_hi_seen[i].end(),false)!=bias_hi_seen[i].end())
                throw std::runtime_error("Incomplete INT16 bias table (expected lo+hi for all 435 channels)");
        }
    }
    return records;
}
Rgb24Reader::Rgb24Reader(std::istream& stream,std::size_t pixels):stream_(stream),bytes_(pixels*3) {
    if(!pixels)throw std::runtime_error("Frame size must be positive");
}
bool Rgb24Reader::read(Frame& frame) {
    stream_.read(bytes_.data(),std::streamsize(bytes_.size()));
    if(stream_.gcount()==0 && stream_.eof())return false;
    if(std::size_t(stream_.gcount())!=bytes_.size())throw std::runtime_error("Truncated RGB24 input frame");
    frame.resize(bytes_.size()/3);
    for(std::size_t i=0;i<frame.size();++i)
        frame[i]=uint8_t(bytes_[3*i])|(uint32_t(uint8_t(bytes_[3*i+1]))<<8)|(uint32_t(uint8_t(bytes_[3*i+2]))<<16);
    return true;
}
Rgb24Writer::Rgb24Writer(std::ostream& stream,std::size_t pixels):stream_(stream),bytes_(pixels*3) {}
void Rgb24Writer::write(const Frame& frame) {
    if(frame.size()*3!=bytes_.size())throw std::runtime_error("Output frame size mismatch");
    for(std::size_t i=0;i<frame.size();++i) {
        const uint32_t px=frame[i];
        bytes_[3*i]=char(px&255u);
        bytes_[3*i+1]=char((px>>8)&255u);
        bytes_[3*i+2]=char((px>>16)&255u);
    }
    stream_.write(bytes_.data(),std::streamsize(bytes_.size()));
    if(!stream_)throw std::runtime_error("Cannot write RGB24 output");
}
void try_enlarge_pipe(int fd,int bytes) {
#ifdef F_SETPIPE_SZ
    if(fd>=0 && bytes>0)(void)fcntl(fd,F_SETPIPE_SZ,bytes);
#else
    (void)fd;(void)bytes;
#endif
}
RawRgb24Reader::RawRgb24Reader(int fd,std::size_t frame_bytes):fd_(fd),frame_bytes_(frame_bytes) {
    if(!frame_bytes_)throw std::runtime_error("Frame byte size must be positive");
    try_enlarge_pipe(fd_);
}
RawRgb24Reader::RawRgb24Reader(std::istream& stream,std::size_t frame_bytes):stream_(&stream),frame_bytes_(frame_bytes) {
    if(!frame_bytes_)throw std::runtime_error("Frame byte size must be positive");
}
bool RawRgb24Reader::read_raw(uint8_t* dst) {
    if(fd_>=0) {
        std::size_t done=0;
        while(done<frame_bytes_) {
            const ssize_t got=::read(fd_,dst+done,frame_bytes_-done);
            if(got<0) {
                if(errno==EINTR)continue;
                throw std::runtime_error("Error reading raw RGB24 input");
            }
            if(got==0) {
                if(done==0)return false;
                throw std::runtime_error("Truncated RGB24 input frame");
            }
            done+=static_cast<std::size_t>(got);
        }
        return true;
    }
    stream_->read(reinterpret_cast<char*>(dst),std::streamsize(frame_bytes_));
    if(stream_->gcount()==0 && stream_->eof())return false;
    if(std::size_t(stream_->gcount())!=frame_bytes_)throw std::runtime_error("Truncated RGB24 input frame");
    return true;
}
RawRgb24Writer::RawRgb24Writer(int fd,std::size_t frame_bytes):fd_(fd),frame_bytes_(frame_bytes) {
    if(!frame_bytes_)throw std::runtime_error("Frame byte size must be positive");
    try_enlarge_pipe(fd_);
}
RawRgb24Writer::RawRgb24Writer(std::ostream& stream,std::size_t frame_bytes):stream_(&stream),frame_bytes_(frame_bytes) {
    if(!frame_bytes_)throw std::runtime_error("Frame byte size must be positive");
}
void RawRgb24Writer::write_raw(const uint8_t* src) {
    if(fd_>=0) {
        std::size_t done=0;
        while(done<frame_bytes_) {
            const ssize_t sent=::write(fd_,src+done,frame_bytes_-done);
            if(sent<0) {
                if(errno==EINTR)continue;
                throw std::runtime_error("Cannot write RGB24 output");
            }
            if(sent==0)throw std::runtime_error("Zero-byte RGB24 output write");
            done+=static_cast<std::size_t>(sent);
        }
        return;
    }
    stream_->write(reinterpret_cast<const char*>(src),std::streamsize(frame_bytes_));
    if(!(*stream_))throw std::runtime_error("Cannot write RGB24 output");
}
void RawRgb24Writer::flush() {
    if(stream_) {
        stream_->flush();
        if(!(*stream_))throw std::runtime_error("Cannot flush RGB24 output");
    }
}
void write_ppm(const std::string& path,const Frame& frame,unsigned w,unsigned h) {
    std::ofstream output(path,std::ios::binary);
    if(!output)throw std::runtime_error("Cannot create output image: "+path);
    output<<"P6\n"<<w<<' '<<h<<"\n255\n";
    Rgb24Writer writer(output,std::size_t(w)*h);writer.write(frame);
}
StreamCounts interpolate_stream(Rgb24Reader& input,Rgb24Writer& output,
    const std::function<void(const Frame&)>& warmup,
    const std::function<Frame(const Frame&)>& interpolate) {
    Frame frame;
    if(!input.read(frame))throw std::runtime_error("Input video contains no complete frames");
    warmup(frame);output.write(frame);
    StreamCounts counts{1,1,0};
    while(input.read(frame)) {
        output.write(interpolate(frame));output.write(frame);
        ++counts.input_frames;++counts.interpolated_frames;counts.output_frames+=2;
    }
    output.write(frame);++counts.output_frames;
    return counts;
}
}
