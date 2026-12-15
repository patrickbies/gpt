#pragma once

#include "nn/Module.h"
#include <cmath>

class RMSNorm : public Module
{
public:
    RMSNorm(size_t dim, float eps = 1e-5f)
        : gamma_(Tensor::ones({dim})),
          eps_(eps)
    {
        gamma_.requires_grad();
    }

    Tensor forward(const Tensor &x) override
    {
        return x * ((x * x).mean(-1, true) + eps_).pow(-0.5f) * gamma_;
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        out.push_back(&gamma_);
    }

private:
    Tensor gamma_;
    float eps_;
};