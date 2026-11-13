// Release builds define NDEBUG; keep asserts on.
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <stdexcept>

#include "../src/math/Tensor.h"

int main()
{
    Tensor a({2, 3}, {1, 2, 3, 4, 5, 6});

    // broadcasting and scalars
    Tensor c = a + Tensor({3}, {10, 20, 30});
    assert(c.shape() == Shape({2, 3}) && c.at({1, 2}) == 36);
    assert((a * 2.0f).at({0, 1}) == 4 && (1.0f - a).at({1, 0}) == -3 && (-a).at({0, 0}) == -1);

    bool threw = false;
    try { a + Tensor({2}, {1, 2}); } catch (const invalid_argument &) { threw = true; }
    assert(threw);

    // transpose is a strided view; reshape must copy it into row-major order
    Tensor t = a.transpose(0, 1); // [[1,4],[2,5],[3,6]]
    assert(!t.is_contiguous() && t.at({2, 1}) == 6);
    Tensor r = t.reshape({6});
    assert(r.is_contiguous() && r.at({1}) == 4 && r.at({2}) == 2);

    // reshape of a contiguous tensor is a view
    Tensor a2 = a.clone();
    a2.reshape({3, 2}).at({2, 1}) = 100;
    assert(a2.at({1, 2}) == 100 && a.at({1, 2}) == 6);

    // matmul, plain and batched with a broadcast rhs
    Tensor m = a.matmul(t); // a @ a^T
    assert(m.shape() == Shape({2, 2}) && m.at({0, 1}) == 32 && m.at({1, 1}) == 77);
    Tensor bm = Tensor::ones({4, 2, 3}).matmul(t);
    assert(bm.shape() == Shape({4, 2, 2}) && bm.at({3, 1, 0}) == 6 && bm.at({3, 1, 1}) == 15);

    // reductions
    assert(a.sum().ndim() == 0 && a.sum().at({}) == 21);
    Tensor s0 = a.sum(0);
    assert(s0.shape() == Shape({3}) && s0.at({2}) == 9);
    Tensor mu = a.mean(-1, true);
    assert(mu.shape() == Shape({2, 1}) && mu.at({1, 0}) == 5);
    assert(t.sum(0).at({1}) == 15);

    puts("tensor tests passed");
}
