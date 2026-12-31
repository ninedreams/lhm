// 多模态媒体解码库（L1/L2 通用，模型无关）。
//
// 定位与边界（docs/architecture.md「多模态」一节）：
//   - 本模块只负责「字节 -> 解码后的像素/采样值/帧」与「图像预处理
//     （smart resize / 归一化 / CHW 变换）」，不含任何模型语义；
//     L3（模型层）负责把解码结果喂进自己的多模态编码器。
//   - 全自研，不引第三方解码库（类比 llama.cpp 自研 stb 系的思路，
//     但代码适配本项目：spdlog 日志、显式错误串、C++17）。
//   - 支持的容器/编码：
//       图片：PNG（8bit，全部 5 种行滤波，不支持 interlace）、
//             JPEG（baseline SOF0 / progressive SOF2；算术编码显式报错）、
//             BMP（24/32bit 无压缩）、PPM/PGM（P5/P6）
//       音频：WAV（PCM u8/s16/s24/s32、float32/64；多声道取均值）+
//             线性插值重采样
//       视频：GIF（87a/89a，自研 LZW，含 interlace 行重排）、
//             AVI/MJPEG（RIFF movi 最小解析 + JPEG 帧）、
//             MP4/MOV（自研 ISO BMFF 解复用 + H.264 解码走
//             thirdparty/openh264，仅 avc1/avc3 视频轨）、
//             帧图片目录（按文件名序逐帧解码）
//     HEVC / 分片 MP4 等明确不支持，显式报错并指引转封装。
//   - 所有解码失败显式返回 false + 错误串，绝不静默产出坏数据。
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace lhm::media {

// ---- 解码结果 ----------------------------------------------------------

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;   // 交织 RGB，3*w*h（alpha 丢弃）
};

struct Audio {
    int sample_rate = 0;
    std::vector<float> pcm_mono;   // 单声道 [-1,1]
};

struct Video {
    std::vector<Image> frames;
    double fps = 8.0;              // GIF 帧延迟折算 / AVI 头部 / 目录默认
};

// 一次多模态输入的一段：文本 or 已解码媒体。
// CLI / Server 负责把路径、base64 变成字节并解码；Engine / 模型层
// 只消费这里的结果。
//
// 元数据（kind）与负载（data）分离：data 是 std::variant，只持有当前
// 种类的一份负载（避免胖结构体同时保留 text/image/audio/video 四份
// 成员带来的拷贝与默认构造成本；新增媒体种类时只扩展 variant 与
// 工厂/访问器，不必改结构体内存布局）。
// kind 与 data 的类型必须一致：优先用 make_* 工厂构造；直接改 kind 时
// 必须先给 data 赋对应类型的值，否则访问器会抛 std::bad_variant_access。
struct ContentPart {
    enum class Kind { Text, Image, Audio, Video };
    using Data = std::variant<std::string, Image, Audio, Video>;

    Kind kind = Kind::Text;
    Data data = std::string{};

    static ContentPart make_text(std::string s) {
        ContentPart p;
        p.kind = Kind::Text;
        p.data = std::move(s);
        return p;
    }
    static ContentPart make_image(Image img) {
        ContentPart p;
        p.kind = Kind::Image;
        p.data = std::move(img);
        return p;
    }
    static ContentPart make_audio(Audio audio) {
        ContentPart p;
        p.kind = Kind::Audio;
        p.data = std::move(audio);
        return p;
    }
    static ContentPart make_video(Video video) {
        ContentPart p;
        p.kind = Kind::Video;
        p.data = std::move(video);
        return p;
    }

    // 负载访问器：kind 与 data 不匹配时抛 std::bad_variant_access。
    std::string& text() { return std::get<std::string>(data); }
    const std::string& text() const { return std::get<std::string>(data); }
    Image& image() { return std::get<Image>(data); }
    const Image& image() const { return std::get<Image>(data); }
    Audio& audio() { return std::get<Audio>(data); }
    const Audio& audio() const { return std::get<Audio>(data); }
    Video& video() { return std::get<Video>(data); }
    const Video& video() const { return std::get<Video>(data); }
};

// ---- 解码 API（魔数探测，字节 -> 结构）----------------------------------
// 失败返回 false 并把人类可读原因写入 *err（err 可为 nullptr）。

bool decode_image(const uint8_t* data, size_t n, Image& out,
                  std::string* err = nullptr);
bool decode_audio(const uint8_t* data, size_t n, int target_rate, Audio& out,
                  std::string* err = nullptr);
bool decode_video(const uint8_t* data, size_t n, int max_frames, Video& out,
                  std::string* err = nullptr);

// ---- 文件入口（读文件 + 目录帧序列展开）---------------------------------

bool load_image_file(const std::string& path, Image& out,
                     std::string* err = nullptr);
bool load_audio_file(const std::string& path, int target_rate, Audio& out,
                     std::string* err = nullptr);
// path：.gif / .avi(.mjpeg) / .mp4(.mov, avc1/avc3) 文件，或「帧图片目录」。
bool load_video(const std::string& path, int max_frames, Video& out,
                std::string* err = nullptr);
// 文本文件整读（CLI /file、server 便捷用）。
bool load_text_file(const std::string& path, std::string& out,
                    std::string* err = nullptr);

// ---- base64（server 的 data URL 用）-------------------------------------

bool base64_decode(std::string_view in, std::vector<uint8_t>& out);
std::string base64_encode(const uint8_t* data, size_t n);

// ---- 各解码器（按格式分发，实现分布在 image_*.cpp / audio.cpp / video.cpp）--

bool decode_png(const uint8_t* data, size_t n, Image& out, std::string* err);
bool decode_jpeg(const uint8_t* data, size_t n, Image& out, std::string* err);
bool decode_bmp(const uint8_t* data, size_t n, Image& out, std::string* err);
bool decode_ppm(const uint8_t* data, size_t n, Image& out, std::string* err);
bool decode_wav(const uint8_t* data, size_t n, int target_rate, Audio& out,
                std::string* err);
// MP3（MPEG-1 / MPEG-2 LSF / MPEG-2.5 Layer III），自研解码器。
bool decode_mp3(const uint8_t* data, size_t n, int target_rate, Audio& out,
                std::string* err);
bool decode_gif(const uint8_t* data, size_t n, int max_frames, Video& out,
                std::string* err);
bool decode_avi_mjpeg(const uint8_t* data, size_t n, int max_frames,
                      Video& out, std::string* err);
// MP4/MOV（ISO BMFF）解复用 + H.264 解码（thirdparty/openh264）。
bool decode_mp4_h264(const uint8_t* data, size_t n, int max_frames, Video& out,
                     std::string* err);

// ---- 图像预处理（Qwen-VL 系语义）-----------------------------------------

// smart_resize：把 (w,h) 调整为 factor 的整数倍并夹进
// [min_pixels, max_pixels] 像素预算（HF Qwen2.5-VL image_processing
// 的 smart_resize 语义；factor = patch*merge）。
void smart_resize(int& w, int& h, int factor, int min_pixels,
                  int max_pixels);

// 双线性缩放（RGB 交织），dst 尺寸由调用方给出（通常来自 smart_resize）。
void resize_bilinear(const uint8_t* src, int sw, int sh, int dw, int dh,
                     std::vector<uint8_t>& out);

// 双三次（bicubic, a=-0.75）+ antialias 缩放（Gemma4 / TV Resize 语义）：
// 输入 src 为 CHW 行主序 f32（C 通道、sh×sw），输出 out 为 CHW dh×dw。
// 可分离实现：每输出像素按 filter_scale 放大的支撑域取 cubic 权重并
// 归一化，权重越界按边界夹紧（与 torchvision resize antialias 一致）。
void resize_bicubic_antialias(const float* src, int sw, int sh, int C,
                              int dw, int dh, std::vector<float>& out);

// Lanczos-3 + antialias 缩放（PIL/torchvision LANCZOS 语义，Muse Glimmer
// 1.5 图像/视频预处理器）：输入/输出布局同 resize_bicubic_antialias。
void resize_lanczos_antialias(const float* src, int sw, int sh, int C,
                              int dw, int dh, std::vector<float>& out);

// RGB -> CHW float32，按通道 mean/std 归一化（out 尺寸 3*dw*dh）。
void normalize_chw(const uint8_t* rgb, int w, int h, const float mean[3],
                   const float stdv[3], std::vector<float>& out);

// ---- 音频重采样（线性插值，任意率 -> target）------------------------------

void resample_pcm(const std::vector<float>& in, int in_rate, int out_rate,
                  std::vector<float>& out);

} // namespace lhm::media
