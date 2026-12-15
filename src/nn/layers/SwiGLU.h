#pragma once

#include "nn/Module.h"
#include <cmath>

class SwiGLU : public Module
{
public:
    SwiGLU(size_t dim, size_t hidden) :
        W1(Tensor::randn({dim, hidden}) * sqrt(1.0f / dim)),
        W2(Tensor::randn({hidden, dim}) * sqrt(1.0f / hidden)),
        W3(Tensor::randn({dim, hidden}) * sqrt(1.0f / dim)),
        b1(Tensor::zeros({hidden})),
        b2(Tensor::zeros({dim})),
        b3(Tensor::zeros({hidden}))
    {
        W1.requires_grad();
        W2.requires_grad();
        W3.requires_grad();
        b1.requires_grad();
        b2.requires_grad();
        b3.requires_grad();
    }

    Tensor forward(const Tensor &x) override
    {
        return ((x.matmul(W1) + b1).silu() * (x.matmul(W3) + b3)).matmul(W2) + b2;
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        out.insert(out.end(), {&W1, &W2, &W3, &b1, &b2, &b3});
    }

private:
    Tensor W1, W2, W3, b1, b2, b3;
};