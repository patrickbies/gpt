// Release builds define NDEBUG; keep asserts on.
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdio>
#include <functional>
#include <stdexcept>

#include "../src/math/Tensor.h"

using Inputs = const vector<Tensor> &;

// Compares autograd against central differences for every element of every input.
static void gradcheck(const char *name, const function<Tensor(Inputs)> &f, vector<Tensor> xs)
{
    Tensor w = Tensor::randn(f(xs).shape()); // random weights, so a wrong grad can't hide behind all-ones
    auto loss = [&] { return (f(xs) * w).sum(); };

    for (Tensor &x : xs)
        x.requires_grad();
    loss().backward();

    NoGrad no_grad;
    const float eps = 1e-3f;

    for (size_t k = 0; k < xs.size(); k++)
    {
        assert(xs[k].grad().shape() == xs[k].shape());
        Tensor flat = xs[k].reshape({xs[k].numel()}); // view: writes go to xs[k]
        Tensor g = xs[k].grad().reshape({xs[k].numel()});

        for (size_t i = 0; i < flat.numel(); i++)
        {
            float v = flat.at({i});
            flat.at({i}) = v + eps;
            float up = loss().at({});
            flat.at({i}) = v - eps;
            float down = loss().at({});
            flat.at({i}) = v;

            float num = (up - down) / (2 * eps), got = g.at({i});
            if (fabs(num - got) > 1e-2f * (1 + fabs(num)))
            {
                printf("gradcheck %s: input %zu[%zu] autograd %g vs numeric %g\n", name, k, i, got, num);
                assert(false);
            }
        }
    }
}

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

    // autograd: every op, with broadcasting on both sides
    Tensor pos = Tensor::randn({2, 1}) * 0.1f + 2.0f; // denominators away from 0
    gradcheck("add", [](Inputs x) { return x[0] + x[1]; }, {Tensor::randn({3, 1}), Tensor::randn({4})});
    gradcheck("sub", [](Inputs x) { return x[0] - x[1]; }, {Tensor::randn({4}), Tensor::randn({3, 1})});
    gradcheck("mul", [](Inputs x) { return x[0] * x[1]; }, {Tensor::randn({2, 3}), Tensor::randn({3})});
    gradcheck("div", [](Inputs x) { return x[0] / x[1]; }, {Tensor::randn({2, 3}), pos});
    gradcheck("scalar", [](Inputs x) { return 2.0f * x[0] - 1.0f + -x[0] / 4.0f + 1.0f / x[1]; },
              {Tensor::randn({2, 1}), pos});
    gradcheck("matmul", [](Inputs x) { return x[0].matmul(x[1]); }, {Tensor::randn({2, 3}), Tensor::randn({3, 4})});
    gradcheck("batched matmul", [](Inputs x) { return x[0].matmul(x[1]); },
              {Tensor::randn({4, 2, 3}), Tensor::randn({3, 5})});
    gradcheck("transposed matmul", [](Inputs x) { return x[0].transpose(0, 1).matmul(x[1]); },
              {Tensor::randn({3, 2}), Tensor::randn({2, 3, 2})});
    gradcheck("sum", [](Inputs x) { return x[0].sum(); }, {Tensor::randn({2, 3})});
    gradcheck("sum dim", [](Inputs x) { return x[0].sum(0); }, {Tensor::randn({2, 3})});
    gradcheck("mean", [](Inputs x) { return x[0].mean(-1, true); }, {Tensor::randn({2, 3})});
    gradcheck("reshape", [](Inputs x) { return x[0].transpose(0, 1).reshape({6}); }, {Tensor::randn({2, 3})});
    gradcheck("contiguous", [](Inputs x) { return x[0].transpose(0, 1).contiguous().sum(1); }, {Tensor::randn({2, 3})});
    gradcheck("reuse", [](Inputs x) { return x[0] * x[0] + x[0].matmul(x[1]).sum(-1, true); },
              {Tensor::randn({2, 3}), Tensor::randn({3, 4})});
    gradcheck("exp", [](Inputs x) { return x[0].exp(); }, {Tensor::randn({2, 3})});
    gradcheck("log", [](Inputs x) { return x[0].log(); }, {pos});
    gradcheck("sqrt", [](Inputs x) { return x[0].sqrt(); }, {pos});
    gradcheck("pow", [](Inputs x) { return x[0].pow(3.0f) + x[1].pow(-1.5f); }, {Tensor::randn({2, 3}), pos});
    gradcheck("tanh", [](Inputs x) { return x[0].tanh(); }, {Tensor::randn({2, 3})});
    gradcheck("max", [](Inputs x) { return x[0].max(1) + x[0].max(0, true).sum(); }, {Tensor::randn({3, 4})});
    gradcheck("softmax", [](Inputs x) { return x[0].softmax() + x[0].softmax(0); }, {Tensor::randn({3, 4})});
    gradcheck("log softmax", [](Inputs x) { return x[0].softmax().log(); }, {Tensor::randn({3, 4})});
    Tensor causal({3, 3}, {0, -INFINITY, -INFINITY, 0, 0, -INFINITY, 0, 0, 0});
    gradcheck("masked softmax", [&](Inputs x) { return (x[0] + causal).softmax(); }, {Tensor::randn({2, 3, 3})});

    // copies of a leaf share its grad; grads accumulate until zero_grad; NoGrad records nothing
    Tensor w = Tensor::ones({2}).requires_grad();
    Tensor w2 = w;
    (w * 3.0f).backward();
    (w * 3.0f).backward();
    assert(w2.grad().at({1}) == 6);
    w2.zero_grad();
    assert(!w.grad().defined());
    {
        NoGrad no_grad;
        threw = false;
        try { (w * 3.0f).backward(); } catch (const logic_error &) { threw = true; }
        assert(threw);
    }

    // in-place writes to a tensor backward still needs are caught; writes to ones it doesn't need are fine
    auto throws = [](auto f) { try { f(); } catch (const logic_error &) { return true; } return false; };
    Tensor v = Tensor::randn({3}).requires_grad();
    Tensor ev = v.exp();
    ev.at({0}) = 0; // exp saves its output
    assert(throws([&] { ev.sum().backward(); }));
    Tensor vv = v * v;
    v.at({1}) = 2; // mul saves its inputs
    assert(throws([&] { vv.sum().backward(); }));
    Tensor v1 = v + 1.0f;
    v.at({2}) = 3; // add saves nothing
    assert(!throws([&] { v1.sum().backward(); }));

    // zero-sized dims: mean over one throws, softmax passes it through
    assert(throws([] { Tensor::zeros({2, 0}).mean(1); }));
    assert(Tensor::zeros({0, 3}).mean(1).shape() == Shape({0}));
    assert(Tensor::zeros({2, 0}).softmax().shape() == Shape({2, 0}));

    puts("tensor tests passed");
}
