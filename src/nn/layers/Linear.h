#pragma once

#include "nn/Module.h"
#include <cmath>

class Linear : public Module
{
public:
    Linear(size_t in_features, size_t out_features)
        : weight_(
              Tensor::randn({in_features, out_features}) * sqrt(1.0f / in_features)),
          bias_(Tensor::zeros({1, out_features}))
    {
        weight_.requires_grad();
        bias_.requires_grad();
    }

    Tensor forward(const Tensor &x) override
    {
        return x.matmul(weight_) + bias_;
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        out.push_back(&weight_);
        out.push_back(&bias_);
    }

private:
    Tensor weight_;
    Tensor bias_;
};