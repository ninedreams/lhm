// examples/views.cpp — Tensor 视图（slice / transpose / view / contiguous）。
//
// 视图是零拷贝的元数据操作：共享底层 Buffer，只改 shape / strides /
// offset；Tensor::f32() 按扁平布局读，非连续视图需要 contiguous() 得到
// 连续副本后才能按行主序访问。
//
// 本示例固定用 cpu 后端（Metal 侧 GPU 内核当前按 buffer 基址读取，
// 带 offset / 非连续 stride 的视图先 contiguous 到 host 再使用）。
#include <cstdio>
#include <vector>

#include "common.h"
#include "duma/duma.h"

using namespace duma;

int main() {
    Context ctx("cpu");

    // 基础矩阵 A (2,3)：
    //   1 2 3
    //   4 5 6
    const std::vector<float> a{1, 2, 3, 4, 5, 6};
    auto ta = ctx.tensor_from(DType::F32, {2, 3}, a.data(),
                              a.size() * sizeof(float), "a");
    ex::expect(ta->is_contiguous(), "fresh tensor is contiguous");
    ex::expect(ta->strides() == Shape({3, 1}), "strides == (3,1)");

    // ---- slice：取第 1 行（(1,3)）------------------------------------------
    auto row1 = ta->slice(0, 1, 1);
    ex::expect(row1->shape() == Shape({1, 3}), "slice(0,1,1).shape == (1,3)");
    ex::expect(row1->offset() == 3, "slice offset == 3 (elements)");
    ex::expect(row1->is_contiguous(), "row slice is still contiguous");
    ex::expect(ex::near(row1->f32(0), 4.f) && ex::near(row1->f32(2), 6.f),
               "row1 values == {4,5,6}");

    // ---- slice：取第 0 列（(2,1)，stride 不连续）---------------------------
    auto col0 = ta->slice(1, 0, 1);
    ex::expect(col0->shape() == Shape({2, 1}), "slice(1,0,1).shape == (2,1)");
    auto col0c = col0->contiguous();
    ex::expect(col0c->is_contiguous(), "col slice contiguous() -> contiguous");
    ex::expect(ex::near(col0c->f32(0), 1.f) && ex::near(col0c->f32(1), 4.f),
               "col0 == {1,4}");

    // ---- transpose：零拷贝元数据视图 --------------------------------------
    auto tt = ctx.transpose(*ta);   // (3,2) 视图，数据不动
    ex::expect(tt->shape() == Shape({3, 2}), "transpose shape == (3,2)");
    ex::expect(!tt->is_contiguous(), "transpose view is non-contiguous");
    ex::expect(tt->buffer() == ta->buffer(), "transpose shares the same buffer");
    auto ttc = tt->contiguous();
    // 转置内容：1 4 / 2 5 / 3 6
    const std::vector<float> want{1, 4, 2, 5, 3, 6};
    ex::expect(ex::all_near(ex::to_vec(*ttc), want),
               "transpose().contiguous() == transpose(A)");

    // ---- view：同元素数换形状 ---------------------------------------------
    auto flat = ta->view({6});
    ex::expect(flat->shape() == Shape({6}), "view({6}) shape");
    ex::expect(flat->buffer() == ta->buffer(), "view shares buffer");
    ex::expect(ex::near(flat->f32(5), 6.f), "flat[5] == 6");

    // ---- matmul 直接消费转置视图（CPU 侧支持 strided 输入）----------------
    // A(2,3) @ A^T(3,2) = [[14,32],[32,77]]
    auto mm = ctx.matmul(*ta, *tt);
    ex::expect(mm->shape() == Shape({2, 2}), "matmul(A, A^T) shape");
    ex::expect(ex::all_near(ex::to_vec(*mm), {14, 32, 32, 77}),
               "matmul consumes transposed view directly");

    return ex::finish("lhm-duma-example-views");
}
