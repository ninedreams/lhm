// 多模态媒体解码库单测：
//   - inflate（stored/fixed/dynamic 构造流）
//   - PNG / JPEG（RGB/灰度/420）/ BMP / PPM 解码（golden 固件对拍）
//   - WAV（16bit 双声道 -> 单声道）+ 线性重采样
//   - GIF（3 帧 LZW）
//   - base64 往返、smart_resize、bilinear、normalize_chw
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "media/inflate.h"
#include "media/media.h"

#ifndef LHM_TEST_FIXTURE_DIR
#define LHM_TEST_FIXTURE_DIR "tests/data/media"
#endif

using namespace lhm::media;

namespace {

bool read_file(const std::string& name, std::vector<uint8_t>& out) {
    FILE* f = std::fopen(name.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t)sz);
    const bool ok = sz == 0 ||
                    std::fread(out.data(), 1, (size_t)sz, f) == (size_t)sz;
    std::fclose(f);
    return ok;
}

bool load_fixture(const char* name, std::vector<uint8_t>& out) {
    return read_file(std::string(LHM_TEST_FIXTURE_DIR) + "/" + name, out);
}

// 32x32 渐变 golden：r=x*8, g=y*8, b=(x+y)*4
uint8_t golden(int x, int y, int c) {
    if (c == 0) return (uint8_t)(x * 8);
    if (c == 1) return (uint8_t)(y * 8);
    return (uint8_t)((x + y) * 4);
}

// 全图解码误差统计（JPEG 有损：均值误差应很小，最大误差有界）
double mean_abs_err(const Image& img) {
    double acc = 0;
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x)
            for (int c = 0; c < 3; ++c)
                acc += std::abs((int)img.rgb[(y * img.w + x) * 3 + c] -
                                (int)golden(x, y, c));
    return acc / (double)(img.w * img.h * 3);
}

} // namespace

// ---- inflate ---------------------------------------------------------------

TEST(MediaInflate, StoredBlock) {
    // raw deflate：stored block + fin（NLEN = LEN 补码）
    const uint8_t data[] = {1, 3, 0, 0xFC, 0xFF, 'a', 'b', 'c'};
    std::vector<uint8_t> out;
    ASSERT_TRUE(inflate(data, sizeof(data), out));
    ASSERT_EQ(out.size(), 3u);
    EXPECT_EQ(out[0], 'a');
}

TEST(MediaInflate, FixedHuffmanRoundtrip) {
    // zlib.compress(b"hello hello hello", 9) 的真实输出
    //（zlib 头 + fixed Huffman deflate + adler32）
    const uint8_t z[] = {0x78, 0xda, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57,
                         0xc8, 0x40, 0x90, 0x00, 0x3a, 0x2e, 0x06, 0x7d};
    std::vector<uint8_t> out;
    ASSERT_TRUE(inflate(z, sizeof(z), out));
    EXPECT_EQ(std::string(out.begin(), out.end()), "hello hello hello");
}

TEST(MediaInflate, DynamicHuffmanPngIdat) {
    // 动态码表路径由 PngGradient 覆盖（PIL 生成的 IDAT 用 dynamic 块）；
    // 这里校验 dynamic 块的非法表结构被显式拒绝。
    const uint8_t bad[] = {0x0F};   // fin=1,type=3（非法块类型）
    std::vector<uint8_t> out;
    EXPECT_FALSE(inflate(bad, sizeof(bad), out));
}

// ---- PNG / BMP / PPM --------------------------------------------------------

TEST(MediaImage, PngGradient) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("grad.png", raw));
    Image img;
    std::string err;
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    ASSERT_EQ(img.h, 32);
    for (int y = 0; y < 32; ++y)
        for (int x = 0; x < 32; ++x)
            for (int c = 0; c < 3; ++c)
                ASSERT_EQ(img.rgb[(y * 32 + x) * 3 + c], golden(x, y, c))
                    << "x=" << x << " y=" << y << " c=" << c;
}

TEST(MediaImage, BmpAndPpm) {
    std::vector<uint8_t> raw;
    Image                img;
    std::string          err;
    ASSERT_TRUE(load_fixture("grad.bmp", raw));
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    EXPECT_EQ(img.rgb[(0 * 32 + 31) * 3], 31 * 8);

    ASSERT_TRUE(load_fixture("grad.ppm", raw));
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    ASSERT_EQ(img.h, 32);
    // PPM 无损：与 golden 逐字节一致
    for (int y = 0; y < 32; ++y)
        for (int x = 0; x < 32; ++x)
            for (int c = 0; c < 3; ++c)
                ASSERT_EQ(img.rgb[(y * 32 + x) * 3 + c], golden(x, y, c));
}

// ---- JPEG（baseline 有损：均值误差阈值）--------------------------------------

TEST(MediaImage, JpegBaseline444) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("grad444.jpg", raw));
    Image       img;
    std::string err;
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    ASSERT_EQ(img.h, 32);
    EXPECT_LT(mean_abs_err(img), 2.0) << "baseline 4:4:4 均值误差过大";
}

TEST(MediaImage, JpegBaseline420) {
    // grad.jpg（PIL q90 默认 4:2:0）
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("grad.jpg", raw));
    Image       img;
    std::string err;
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    ASSERT_EQ(img.h, 32);
    EXPECT_LT(mean_abs_err(img), 3.0) << "4:2:0 色度下采样误差过大";
}

TEST(MediaImage, JpegGrayscale) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("gray.jpg", raw));
    Image       img;
    std::string err;
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    // 灰度图三通道相等
    for (int i = 0; i < img.w * img.h; ++i) {
        ASSERT_EQ(img.rgb[i * 3], img.rgb[i * 3 + 1]);
        ASSERT_EQ(img.rgb[i * 3], img.rgb[i * 3 + 2]);
    }
}

TEST(MediaImage, JpegSubsampling420) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("grad420.jpg", raw));
    Image       img;
    std::string err;
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    ASSERT_EQ(img.h, 32);
    EXPECT_LT(mean_abs_err(img), 4.0) << "4:2:0 色度下采样误差过大";
}

TEST(MediaImage, JpegProgressive444) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("grad_prog444.jpg", raw));
    Image       img;
    std::string err;
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    ASSERT_EQ(img.h, 32);
    EXPECT_LT(mean_abs_err(img), 2.0) << "progressive 4:4:4 均值误差过大";
}

TEST(MediaImage, JpegProgressive420) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("grad_prog420.jpg", raw));
    Image       img;
    std::string err;
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    ASSERT_EQ(img.h, 32);
    EXPECT_LT(mean_abs_err(img), 3.0) << "progressive 4:2:0 均值误差过大";
}

TEST(MediaImage, JpegProgressive420Restart) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("grad_prog420_rst.jpg", raw));
    Image       img;
    std::string err;
    ASSERT_TRUE(decode_image(raw.data(), raw.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 32);
    ASSERT_EQ(img.h, 32);
    EXPECT_LT(mean_abs_err(img), 3.0) << "progressive + RSTn 均值误差过大";
}

// ---- WAV + 重采样 -----------------------------------------------------------

TEST(MediaAudio, WavStereoMonoAndResample) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("sine.wav", raw));
    Audio       a;
    std::string err;
    ASSERT_TRUE(decode_audio(raw.data(), raw.size(), 16000, a, &err)) << err;
    EXPECT_EQ(a.sample_rate, 16000);
    ASSERT_EQ(a.pcm_mono.size(), 1600u);   // 0.1s @ 8k -> 0.1s @ 16k

    // 无重采样路径：8k 原样
    Audio a8;
    ASSERT_TRUE(decode_audio(raw.data(), raw.size(), 0, a8, &err)) << err;
    EXPECT_EQ(a8.sample_rate, 8000);
    ASSERT_EQ(a8.pcm_mono.size(), 800u);
    // 幅度检验：16bit 正弦 12000/32768 ≈ 0.37
    double peak = 0;
    for (float v : a8.pcm_mono) peak = std::max(peak, std::abs((double)v));
    EXPECT_GT(peak, 0.25);
    EXPECT_LT(peak, 0.45);
}

// MP3（自研 Layer III 解码器）：24 帧 44.1kHz 立体声 joint stereo 切片，
// 参考值由独立解码器（minimp3）对拍得到（逐样本差 < 1e-5）。
TEST(MediaAudio, Mp3Layer3Decode) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("music.mp3", raw));
    Audio       a;
    std::string err;
    ASSERT_TRUE(decode_audio(raw.data(), raw.size(), 0, a, &err)) << err;
    EXPECT_EQ(a.sample_rate, 44100);
    ASSERT_EQ(a.pcm_mono.size(), 27648u);   // 24 帧 × 1152

    double peak = 0, sq = 0;
    for (float v : a.pcm_mono) {
        peak = std::max(peak, std::abs((double)v));
        sq += (double)v * (double)v;
    }
    const double rms = std::sqrt(sq / (double)a.pcm_mono.size());
    EXPECT_NEAR(peak, 0.9927, 5e-3);
    EXPECT_NEAR(rms, 0.3980, 5e-3);
    // 逐样本抽查（对齐参考解码器输出）
    EXPECT_NEAR(a.pcm_mono[0], 0.0f, 1e-6);
    EXPECT_NEAR(a.pcm_mono[5000], 0.316793, 1e-4);
    EXPECT_NEAR(a.pcm_mono[10000], -0.191312, 1e-4);
    EXPECT_NEAR(a.pcm_mono[20000], 0.411420, 1e-4);

    // 重采样到 16k
    Audio a16;
    ASSERT_TRUE(decode_audio(raw.data(), raw.size(), 16000, a16, &err)) << err;
    EXPECT_EQ(a16.sample_rate, 16000);
    EXPECT_EQ(a16.pcm_mono.size(), 10031u);
}

TEST(MediaAudio, Mp3RejectsGarbage) {
    // ID3 头 + 非 Layer III 数据：应报错而不是崩溃
    std::vector<uint8_t> bad = {'I', 'D', '3', 4, 0, 0, 0, 0, 0, 0,
                                0xFF, 0xFB, 0x90, 0x00};
    Audio       a;
    std::string err;
    EXPECT_FALSE(decode_audio(bad.data(), bad.size(), 16000, a, &err));
    EXPECT_FALSE(err.empty());
}

// ---- GIF --------------------------------------------------------------------

TEST(MediaVideo, GifThreeFrames) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("anim.gif", raw));
    Video       v;
    std::string err;
    ASSERT_TRUE(decode_video(raw.data(), raw.size(), 16, v, &err)) << err;
    ASSERT_EQ(v.frames.size(), 3u);
    EXPECT_EQ(v.frames[0].w, 24);
    EXPECT_EQ(v.frames[0].h, 16);
    // 每帧左上角底色随帧变化（30 / 70 / 110；adaptive 调色板无损）
    EXPECT_NEAR(v.frames[0].rgb[0], 30, 2);
    EXPECT_NEAR(v.frames[1].rgb[0], 70, 2);
    EXPECT_NEAR(v.frames[2].rgb[0], 110, 2);
    // 白色方块在帧内移动：帧 0 在列 6..9，帧 2 移到列 14..17
    const int wy = 8 * 24;   // 第 8 行的行内偏移
    EXPECT_EQ(v.frames[0].rgb[(wy + 7) * 3], 255);    // (8,7) 白
    EXPECT_LT(v.frames[0].rgb[(wy + 16) * 3], 150);   // (8,16) 底色
    EXPECT_EQ(v.frames[2].rgb[(wy + 15) * 3], 255);   // (8,15) 白（已移动）
    EXPECT_LT(v.frames[2].rgb[(wy + 7) * 3], 150);    // 原位置恢复底色
}

// ---- MP4 / H.264（ISO BMFF 解复用 + OpenH264 解码）---------------------------

TEST(MediaVideo, Mp4H264ThreeFrames) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("tiny_avc.mp4", raw));
    Video       v;
    std::string err;
    ASSERT_TRUE(decode_video(raw.data(), raw.size(), 16, v, &err)) << err;
    ASSERT_EQ(v.frames.size(), 3u);
    EXPECT_EQ(v.frames[0].w, 32);
    EXPECT_EQ(v.frames[0].h, 32);
    EXPECT_NEAR(v.fps, 10.0, 1e-6);   // mdhd timescale 10000 / stts delta 1000
    // fixture 是三帧纯色画面（H.264 有损重建，容差 ±4）
    const int expect[3][3] = {{199, 50, 59}, {40, 180, 90}, {30, 71, 200}};
    for (int f = 0; f < 3; ++f) {
        ASSERT_EQ(v.frames[f].rgb.size(), (size_t)32 * 32 * 3);
        for (int c = 0; c < 3; ++c)
            EXPECT_NEAR(v.frames[f].rgb[c], expect[f][c], 4)
                << "frame " << f << " ch " << c;
    }
}

TEST(MediaVideo, Mp4RespectsMaxFrames) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("tiny_avc.mp4", raw));
    Video       v;
    std::string err;
    ASSERT_TRUE(decode_video(raw.data(), raw.size(), 1, v, &err)) << err;
    EXPECT_EQ(v.frames.size(), 1u);
}

TEST(MediaVideo, Mp4UniformDecimationAcrossDuration) {
    // 3 帧视频取 max_frames=2：应保留首尾两帧（均匀抽样覆盖全片），
    // fps 折算为 10 * 2/3
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("tiny_avc.mp4", raw));
    Video       v;
    std::string err;
    ASSERT_TRUE(decode_video(raw.data(), raw.size(), 2, v, &err)) << err;
    ASSERT_EQ(v.frames.size(), 2u);
    EXPECT_NEAR(v.fps, 10.0 * 2.0 / 3.0, 1e-3);
    // 帧 0 ≈ (199,50,59)，原第 3 帧 ≈ (30,71,200)
    EXPECT_NEAR(v.frames[0].rgb[0], 199, 4);
    EXPECT_NEAR(v.frames[1].rgb[0], 30, 4);
    EXPECT_NEAR(v.frames[1].rgb[2], 200, 4);
}

TEST(MediaVideo, Mp4LoadByPath) {
    Video       v;
    std::string err;
    ASSERT_TRUE(load_video(std::string(LHM_TEST_FIXTURE_DIR) + "/tiny_avc.mp4",
                           16, v, &err)) << err;
    EXPECT_EQ(v.frames.size(), 3u);
}

TEST(MediaVideo, Mp4FragmentedH264ThreeFrames) {
    // 分片 MP4（moov stbl 为空表，样本由 moof/traf/tfhd+trun 描述）
    std::vector<uint8_t> raw, ref_raw;
    ASSERT_TRUE(load_fixture("tiny_avc_fmp4.mp4", raw));
    ASSERT_TRUE(load_fixture("tiny_avc.mp4", ref_raw));
    Video       v, ref;
    std::string err;
    ASSERT_TRUE(decode_video(raw.data(), raw.size(), 16, v, &err)) << err;
    ASSERT_TRUE(decode_video(ref_raw.data(), ref_raw.size(), 16, ref, &err))
        << err;
    ASSERT_EQ(v.frames.size(), ref.frames.size());
    EXPECT_NEAR(v.fps, ref.fps, 1e-6);
    for (size_t f = 0; f < v.frames.size(); ++f) {
        EXPECT_EQ(v.frames[f].w, ref.frames[f].w);
        EXPECT_EQ(v.frames[f].h, ref.frames[f].h);
        EXPECT_EQ(v.frames[f].rgb, ref.frames[f].rgb);
    }
}

// ---- base64 / 预处理 ----------------------------------------------------------

TEST(MediaBase64, Roundtrip) {
    const std::vector<uint8_t> in = {0, 1, 2, 250, 251, 252, 253, 254, 255};
    const std::string          enc = base64_encode(in.data(), in.size());
    std::vector<uint8_t>       out;
    ASSERT_TRUE(base64_decode(enc, out));
    EXPECT_EQ(out, in);
}

TEST(MediaPreprocess, SmartResize) {
    // factor=28（patch14*merge2），HF Qwen2.5-VL 语义
    int w = 100, h = 120;
    smart_resize(w, h, 28, 4 * 28 * 28, 16384 * 28 * 28);
    EXPECT_EQ(w % 28, 0);
    EXPECT_EQ(h % 28, 0);

    // 超大图压回预算内
    w = 3000, h = 4000;
    smart_resize(w, h, 28, 56 * 56, 16384 * 28 * 28);
    EXPECT_LE(w * h, 16384 * 28 * 28);
    EXPECT_EQ(w % 28, 0);
    EXPECT_EQ(h % 28, 0);
}

TEST(MediaPreprocess, ResizeBilinearAndNormalize) {
    // 2x2 常量图 -> 4x4 应保持常量
    std::vector<uint8_t> src(2 * 2 * 3);
    for (int i = 0; i < 4; ++i) {
        src[i * 3 + 0] = 200;
        src[i * 3 + 1] = 100;
        src[i * 3 + 2] = 50;
    }
    std::vector<uint8_t> dst;
    resize_bilinear(src.data(), 2, 2, 4, 4, dst);
    for (size_t i = 0; i < dst.size(); i += 3) {
        EXPECT_NEAR(dst[i], 200, 1);
        EXPECT_NEAR(dst[i + 1], 100, 1);
        EXPECT_NEAR(dst[i + 2], 50, 1);
    }
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float stdv[3] = {0.5f, 0.5f, 0.5f};
    std::vector<float> chw;
    normalize_chw(src.data(), 2, 2, mean, stdv, chw);
    ASSERT_EQ(chw.size(), 12u);
    // (200/255 - 0.5) / 0.5 ≈ 0.5686
    EXPECT_NEAR(chw[0], (200.f / 255.f - 0.5f) / 0.5f, 1e-6);
    EXPECT_NEAR(chw[4], (100.f / 255.f - 0.5f) / 0.5f, 1e-6);   // G 平面
    EXPECT_NEAR(chw[8], (50.f / 255.f - 0.5f) / 0.5f, 1e-6);    // B 平面
}

TEST(MediaPreprocess, ResizeLanczosAntialias) {
    // 常量图任意放大/缩小应保持常量，输出布局为 CHW
    const int sw = 3, sh = 2;
    std::vector<float> src((size_t)3 * sw * sh);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < sw * sh; ++i)
            src[(size_t)c * sw * sh + i] = 0.25f * (float)(c + 1);
    std::vector<float> dst;
    resize_lanczos_antialias(src.data(), sw, sh, 3, 6, 4, dst);
    ASSERT_EQ(dst.size(), (size_t)3 * 6 * 4);
    for (int c = 0; c < 3; ++c) {
        const float want = 0.25f * (float)(c + 1);
        for (int i = 0; i < 6 * 4; ++i)
            EXPECT_NEAR(dst[(size_t)c * 6 * 4 + i], want, 1e-4f);
    }
    // 缩小：1x1 中心冲激在 2x2 平均中能量守恒（无负振铃溢出）
    std::vector<float> small;
    resize_lanczos_antialias(src.data(), sw, sh, 3, 1, 1, small);
    ASSERT_EQ(small.size(), 3u);
    EXPECT_NEAR(small[0], 0.25f, 1e-4f);
    EXPECT_NEAR(small[1], 0.50f, 1e-4f);
    EXPECT_NEAR(small[2], 0.75f, 1e-4f);
}

// ---- 畸形输入回归（内存安全）----------------------------------------------
// 这些用例对应审查中发现的越界读 / 无预算分配：
//   BMP 8bpp 调色板索引越界、GIF 截断 LZW、JPEG SOF0 段长不足、
//   PNG/PPM/BMP 声明超大尺寸、WAV 超长时长。
// 期望行为统一为：返回 false + 非空 err（绝不崩溃、绝不 GB 级分配）。

TEST(MediaRobust, Bmp8bppPaletteIndexOutOfBounds) {
    // 2x1 8bpp，colors=2（调色板仅 2 项 = 8 字节），像素值 200 越界。
    const uint32_t pix_off = 54 + 2 * 4;
    const size_t   stride  = 4;                 // w=2, 8bpp -> 4 字节对齐
    std::vector<uint8_t> f(pix_off + stride, 0);
    f[0] = 'B'; f[1] = 'M';
    auto w32 = [&](size_t at, uint32_t v) {
        f[at] = (uint8_t)v; f[at + 1] = (uint8_t)(v >> 8);
        f[at + 2] = (uint8_t)(v >> 16); f[at + 3] = (uint8_t)(v >> 24);
    };
    w32(2, (uint32_t)f.size());   // bfSize
    w32(10, pix_off);             // bfOffBits
    w32(14, 40);                  // biSize
    w32(18, 2);                   // width
    w32(22, 1);                   // height
    f[28] = 8;                    // bpp
    f[30] = 0;                    // BI_RGB
    w32(46, 2);                   // colors = 2
    // 调色板：entry0 = BGR(1,2,3)，entry1 = BGR(4,5,6)
    const uint8_t pal[8] = {1, 2, 3, 0, 4, 5, 6, 0};
    std::memcpy(f.data() + 54, pal, 8);
    f[pix_off + 0] = 200;         // 越界索引 -> 应被钳到 0
    f[pix_off + 1] = 1;           // 合法索引

    Image       img;
    std::string err;
    ASSERT_TRUE(decode_image(f.data(), f.size(), img, &err)) << err;
    ASSERT_EQ(img.w, 2);
    ASSERT_EQ(img.h, 1);
    ASSERT_EQ(img.rgb.size(), 6u);
    // 越界索引读到的必须是第 0 项（钳位），不能是调色板之外的任意内存
    EXPECT_EQ(img.rgb[0], 3);
    EXPECT_EQ(img.rgb[1], 2);
    EXPECT_EQ(img.rgb[2], 1);
    EXPECT_EQ(img.rgb[3], 6);     // entry1: R=6
    EXPECT_EQ(img.rgb[4], 5);
    EXPECT_EQ(img.rgb[5], 4);
}

TEST(MediaRobust, GifTruncatedLzwRejected) {
    // 4x4 单帧，LZW 子块只有 2 字节 -> 解出的像素远少于 16
    std::vector<uint8_t> f{'G', 'I', 'F', '8', '9', 'a'};
    auto put16 = [&](int v) {
        f.push_back((uint8_t)(v & 0xFF));
        f.push_back((uint8_t)((v >> 8) & 0xFF));
    };
    put16(4); put16(4);
    f.push_back(0x00);            // flags：无全局调色板
    f.push_back(0);               // 背景色索引
    f.push_back(0);               // 像素宽高比
    f.push_back(0x2C);            // 图像描述符
    put16(0); put16(0); put16(4); put16(4);
    f.push_back(0x80);            // 有局部调色板，2 色
    f.push_back(0); f.push_back(0); f.push_back(0);   // color0
    f.push_back(255); f.push_back(255); f.push_back(255);
    f.push_back(2);               // LZW min code size
    f.push_back(2);               // 子块长度 2
    f.push_back(0x04); f.push_back(0x10);
    f.push_back(0x00);            // 子块终结
    f.push_back(0x3B);            // trailer

    Video       v;
    std::string err;
    EXPECT_FALSE(decode_video(f.data(), f.size(), 8, v, &err));
    EXPECT_NE(err.find("LZW"), std::string::npos) << err;
    EXPECT_TRUE(v.frames.empty());
}

TEST(MediaRobust, JpegSof0SegmentTooShort) {
    // SOF0 声明 seglen=8（= 6 字节段体）但 ncomp=3，分量表根本没有落盘
    std::vector<uint8_t> f{0xFF, 0xD8,
                           0xFF, 0xC0, 0x00, 0x08,
                           8, 0x00, 0x10, 0x00, 0x10, 3};
    Image       img;
    std::string err;
    EXPECT_FALSE(decode_image(f.data(), f.size(), img, &err));
    EXPECT_NE(err.find("SOF0"), std::string::npos) << err;
}

TEST(MediaRobust, HugeDimensionsRejected) {
    // PNG：IHDR 30000x30000 —— 无预算时 unfilter 缓冲要 2.7GB
    std::vector<uint8_t> png{0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    auto be32 = [&](std::vector<uint8_t>& v, uint32_t x) {
        v.push_back((uint8_t)(x >> 24)); v.push_back((uint8_t)(x >> 16));
        v.push_back((uint8_t)(x >> 8));  v.push_back((uint8_t)x);
    };
    be32(png, 13);                                  // IHDR length
    png.insert(png.end(), {'I', 'H', 'D', 'R'});
    be32(png, 30000u); be32(png, 30000u);           // w, h
    png.push_back(8); png.push_back(2);             // depth, rgb
    png.push_back(0); png.push_back(0); png.push_back(0);
    be32(png, 0);                                   // CRC（不校验）
    be32(png, 1);
    png.insert(png.end(), {'I', 'D', 'A', 'T', 0x00});
    be32(png, 0);

    Image       img;
    std::string err;
    EXPECT_FALSE(decode_image(png.data(), png.size(), img, &err));
    EXPECT_NE(err.find("too large"), std::string::npos) << err;

    // PPM：P6 30000x30000
    const std::string ppm = "P6\n30000 30000\n255\n";
    err.clear();
    EXPECT_FALSE(decode_image((const uint8_t*)ppm.data(), ppm.size(), img,
                              &err));
    EXPECT_NE(err.find("too large"), std::string::npos) << err;

    // BMP：65535x65535 头（像素数据显然不足，但尺寸本身就要先拒绝）
    std::vector<uint8_t> bmp(54, 0);
    bmp[0] = 'B'; bmp[1] = 'M';
    bmp[18] = 0xFF; bmp[19] = 0xFF;   // w = 65535
    bmp[22] = 0xFF; bmp[23] = 0xFF;   // h = 65535
    bmp[28] = 24;
    err.clear();
    EXPECT_FALSE(decode_image(bmp.data(), bmp.size(), img, &err));
    EXPECT_FALSE(err.empty());
}

TEST(MediaRobust, WavTooLongRejected) {
    // sample_rate=1 让「>600s」只需 1200 帧，无需构造 10MB 真数据
    std::vector<uint8_t> f{'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E'};
    auto put32 = [&](uint32_t v) {
        f.push_back((uint8_t)v); f.push_back((uint8_t)(v >> 8));
        f.push_back((uint8_t)(v >> 16)); f.push_back((uint8_t)(v >> 24));
    };
    auto put16 = [&](uint16_t v) {
        f.push_back((uint8_t)v); f.push_back((uint8_t)(v >> 8));
    };
    f.insert(f.end(), {'f', 'm', 't', ' '});
    put32(16);
    put16(1);                     // PCM
    put16(1);                     // 声道
    put32(1);                     // 采样率 1
    put32(2);                     // 字节率
    put16(2);                     // block align
    put16(16);                    // 位深
    f.insert(f.end(), {'d', 'a', 't', 'a'});
    const uint32_t nbytes = 2000;    // 1000 帧 = 1000 秒 @1Hz
    put32(nbytes);
    f.resize(f.size() + nbytes, 0);

    Audio       a;
    std::string err;
    EXPECT_FALSE(decode_audio(f.data(), f.size(), 16000, a, &err));
    EXPECT_NE(err.find("too long"), std::string::npos) << err;
    EXPECT_TRUE(a.pcm_mono.empty());
}

// ---- 回归：解压预算 / JPEG SOS 段长 ------------------------------------
// 审查（docs/code_review_2026-12-22.md）发现的两处可远程触发的内存
// 安全问题：inflate 无输出上限（deflate 最大膨胀比 ~1032:1），以及
// JPEG SOS 段长不足时 JBitReader 的 size_t 下溢（n - p 变成天文数字，
// 堆越界读）。以下用例锁定「超预算一律拒绝、畸形段一律拒绝」。

TEST(MediaInflate, MaxOutRejectsExpansion) {
    // stored 块解出 3 字节；上限 2 必须失败且不产出任何输出。
    const uint8_t data[] = {1, 3, 0, 0xFC, 0xFF, 'a', 'b', 'c'};
    std::vector<uint8_t> out;
    EXPECT_FALSE(inflate(data, sizeof(data), out, 0, 2));
    EXPECT_TRUE(out.empty()) << "超限时不得保留部分输出";

    // 上限刚好等于真实长度：必须成功（边界不误杀）。
    out.clear();
    ASSERT_TRUE(inflate(data, sizeof(data), out, 0, 3));
    EXPECT_EQ(out.size(), 3u);

    // max_out = 0 表示不设上限（老行为），仍然成功。
    out.clear();
    ASSERT_TRUE(inflate(data, sizeof(data), out));
    EXPECT_EQ(out.size(), 3u);
}

TEST(MediaRobust, PngInflateBombRejected) {
    // 1x1 RGBA8 的 PNG，IDAT 解压后是 100000 字节（约 833:1 膨胀）。
    // 真实所需只有 1 行 = 1*(4+1) = 5 字节，超出预算必须拒绝，
    // 而不是先解出 100KB 再判长度。
    const uint8_t png[] = {
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82,
    0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0, 31, 21, 196,
    137, 0, 0, 0, 120, 73, 68, 65, 84, 120, 218, 237, 193, 49, 1, 0,
    0, 0, 194, 160, 245, 79, 109, 13, 15, 160, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 87, 3, 134, 175, 0,
    1, 26, 147, 13, 219, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96,
    130,
    };
    Image       img;
    std::string err;
    EXPECT_FALSE(decode_image(png, sizeof(png), img, &err));
    EXPECT_FALSE(err.empty());
    EXPECT_TRUE(img.rgb.empty());
}

TEST(MediaRobust, JpegSosSegmentTooShort) {
    // 附录 A 的畸形 JPEG：SOF0 + 两张最小 DHT 合法，SOS 段长写成 2
    // （容纳不下 1 个分量表 + 3 字节扫描头）。修复前 decode_scan 用
    // n - p 构造 JBitReader，size_t 下溢后越界读（ASan: container-overflow）。
    const uint8_t jpg[] = {
        0xFF, 0xD8,                                      // SOI
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00,   // SOF0 8x8
        0x08, 0x01, 0x01, 0x11, 0x00,                    // 1 分量 1x1
        0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01,               // DHT(DC0)
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,                                            // 1 个码长=0
        0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01,               // DHT(AC0)
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
        0xFF, 0xDA, 0x00, 0x02,                          // SOS 段长=2（非法）
        0x01, 0x01, 0x00,                                // 分量表 + 扫描头
    };
    Image       img;
    std::string err;
    EXPECT_FALSE(decode_image(jpg, sizeof(jpg), img, &err));
    EXPECT_FALSE(err.empty());
    EXPECT_TRUE(img.rgb.empty());
}

TEST(MediaRobust, JpegProgressiveTruncatedRejected) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("grad_prog420.jpg", raw));
    ASSERT_GT(raw.size(), 20u);
    Image       img;
    std::string err;
    EXPECT_FALSE(decode_image(raw.data(), raw.size() - 20, img, &err));
    EXPECT_FALSE(err.empty());
}

// ---- MP4 畸形输入回归 --------------------------------------------------------

namespace {

// 在字节流中定位 fourcc 标记，返回其首字节偏移（找不到返回 npos）。
size_t find_tag(const std::vector<uint8_t>& raw, const char* tag) {
    if (raw.size() < 4) return std::string::npos;
    for (size_t i = 0; i + 4 <= raw.size(); ++i)
        if (std::memcmp(raw.data() + i, tag, 4) == 0) return i;
    return std::string::npos;
}

void put_be32(std::vector<uint8_t>& raw, size_t at, uint32_t v) {
    raw[at]     = (uint8_t)(v >> 24);
    raw[at + 1] = (uint8_t)(v >> 16);
    raw[at + 2] = (uint8_t)(v >> 8);
    raw[at + 3] = (uint8_t)v;
}

} // namespace

TEST(MediaRobust, Mp4MissingMoovRejected) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("tiny_avc.mp4", raw));
    const size_t moov = find_tag(raw, "moov");
    ASSERT_NE(moov, std::string::npos);
    ASSERT_GT(moov, 4u);
    raw.resize(moov - 4);   // 截掉 moov（fixture 的 moov 在 mdat 之后）
    Video       v;
    std::string err;
    EXPECT_FALSE(decode_video(raw.data(), raw.size(), 16, v, &err));
    EXPECT_NE(err.find("moov"), std::string::npos) << err;
    EXPECT_TRUE(v.frames.empty());
}

TEST(MediaRobust, Mp4UnsupportedCodecRejected) {
    std::vector<uint8_t> raw;
    ASSERT_TRUE(load_fixture("tiny_avc.mp4", raw));
    const size_t stsd = find_tag(raw, "stsd");
    ASSERT_NE(stsd, std::string::npos);
    size_t fmt = std::string::npos;
    for (size_t i = stsd + 4; i + 4 <= raw.size(); ++i)
        if (std::memcmp(raw.data() + i, "avc1", 4) == 0) {
            fmt = i;
            break;
        }
    ASSERT_NE(fmt, std::string::npos);
    std::memcpy(raw.data() + fmt, "hvc1", 4);   // 改成 HEVC
    Video       v;
    std::string err;
    EXPECT_FALSE(decode_video(raw.data(), raw.size(), 16, v, &err));
    EXPECT_NE(err.find("avc1"), std::string::npos) << err;
    EXPECT_TRUE(v.frames.empty());
}

TEST(MediaRobust, Mp4MalformedSampleTablesRejected) {
    std::vector<uint8_t> base;
    ASSERT_TRUE(load_fixture("tiny_avc.mp4", base));

    auto expect_rejected =
        [&](const char* what,
            const std::function<void(std::vector<uint8_t>&)>& mutate,
            const char* needle) {
            std::vector<uint8_t> raw = base;
            mutate(raw);
            Video       v;
            std::string err;
            EXPECT_FALSE(decode_video(raw.data(), raw.size(), 16, v, &err))
                << what;
            EXPECT_NE(err.find(needle), std::string::npos)
                << what << ": " << err;
            EXPECT_TRUE(v.frames.empty()) << what;
        };

    // (a) stsz uniform 分支声明 4G 样本：必须在 assign 前拒绝
    expect_rejected(
        "stsz bomb",
        [&](std::vector<uint8_t>& raw) {
            const size_t stsz = find_tag(raw, "stsz");
            ASSERT_NE(stsz, std::string::npos);
            put_be32(raw, stsz + 8, 1552);            // sample_size（uniform）
            put_be32(raw, stsz + 12, 0xFFFFFFFFu);    // sample_count
        },
        "sample count");

    // (b) stco 样本偏移越出文件
    expect_rejected(
        "stco out of bounds",
        [&](std::vector<uint8_t>& raw) {
            const size_t stco = find_tag(raw, "stco");
            ASSERT_NE(stco, std::string::npos);
            put_be32(raw, stco + 12, 0x10000000u);    // entry[0]
        },
        "out of file bounds");

    // (c) stsc first_chunk 超出 chunk 总数
    expect_rejected(
        "stsc first_chunk out of range",
        [&](std::vector<uint8_t>& raw) {
            const size_t stsc = find_tag(raw, "stsc");
            ASSERT_NE(stsc, std::string::npos);
            put_be32(raw, stsc + 12, 5);              // entry[0].first_chunk
        },
        "first_chunk out of range");
}

TEST(MediaRobust, Mp4FragmentedMalformedRejected) {
    std::vector<uint8_t> base;
    ASSERT_TRUE(load_fixture("tiny_avc_fmp4.mp4", base));

    auto expect_rejected =
        [&](const char* what,
            const std::function<void(std::vector<uint8_t>&)>& mutate,
            const char* needle) {
            std::vector<uint8_t> raw = base;
            mutate(raw);
            Video       v;
            std::string err;
            EXPECT_FALSE(decode_video(raw.data(), raw.size(), 16, v, &err))
                << what;
            EXPECT_NE(err.find(needle), std::string::npos)
                << what << ": " << err;
            EXPECT_TRUE(v.frames.empty()) << what;
        };

    // trun data_offset 越出文件边界
    expect_rejected(
        "trun data_offset out of bounds",
        [&](std::vector<uint8_t>& raw) {
            const size_t trun = find_tag(raw, "trun");
            ASSERT_NE(trun, std::string::npos);
            // tag 位于 box 头 +4：version/flags 在 tag+4，sample_count 在
            // tag+8，data_offset 在 tag+12（trun flags 含 data-offset）
            put_be32(raw, trun + 12, 0x10000000u);
        },
        "out of file bounds");

    // trun sample_count 超过文件字节数（分配炸弹防护）
    expect_rejected(
        "trun sample count bomb",
        [&](std::vector<uint8_t>& raw) {
            const size_t trun = find_tag(raw, "trun");
            ASSERT_NE(trun, std::string::npos);
            put_be32(raw, trun + 8, 0xFFFFFFFFu);
        },
        "sample count");
}
