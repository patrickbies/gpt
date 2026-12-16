#pragma once

#include "nn/Module.h"
#include <cmath>

class SwiGLU : public Module
{
public:
    // out_scale multiplies the init of W2, the projection that writes into the residual stream.
    SwiGLU(size_t dim, size_t hidden, float out_scale) :
        W1(Tensor::randn({dim, hidden}) * sqrt(1.0f / dim)),
        W2(Tensor::randn({hidden, dim}) * (sqrt(1.0f / hidden) * out_scale)),
        W3(Tensor::randn({dim, hidden}) * sqrt(1.0f / dim))
    {
        W1.requires_grad();
        W2.requires_grad();
        W3.requires_grad();
    }

    Tensor forward(const Tensor &x) override
    {
        return (x.matmul(W1).silu() * x.matmul(W3)).matmul(W2);
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        out.insert(out.end(), {&W1, &W2, &W3});
    }

private:
    Tensor W1, W2, W3;
};