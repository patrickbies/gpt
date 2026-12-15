#pragma once

#include "../math/Tensor.h"
#include <cmath>
#include <vector>

class AdamW
{
public:
    AdamW(vector<Tensor *> params, float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
          float eps = 1e-8f, float weight_decay = 0.01f)
        : params_(std::move(params)), lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps), wd_(weight_decay)
    {
    }

    void step()
    {
    }

private:
    vector<Tensor *> params_;
    vector<Tensor> m_, v_;
    float lr_, beta1_, beta2_, eps_, wd_;
    size_t t_ = 0;
};