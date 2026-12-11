// 自研 DEFLATE（RFC 1951）解压：PNG IDAT 用。
// 只做解码（inflate），不做压缩。正确性优先于速度（解码后还有
// unfilter / 像素拷贝，PPM 级图像下不是瓶颈）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lhm::media {

// 解压 zlib 包装（RFC 1950：2 字节头 + deflate 流 + adler32）或裸
// deflate 流。zlib 包装由头两个字节探测（CMF/FLG 校验）。
// 失败返回 false（截断 / 非法码表 / 距离越界等）。
//
// `max_out > 0` 时限制输出字节数：超过立即失败（返回 false）。
// 这是防解压炸弹的唯一关口——deflate 的最大膨胀比约 1032:1，
// 不设上限时一个几十 KB 的请求体可以解出数十 GB。
bool inflate(const uint8_t* data, size_t n, std::vector<uint8_t>& out,
             size_t hint = 0, size_t max_out = 0);

} // namespace lhm::media
