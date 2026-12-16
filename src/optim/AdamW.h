#pragma once

#include "math/Tensor.h"
#include <cmath>
#include <vector>

class AdamW
{
public:
    AdamW(vector<Tensor *> params, float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
          float eps = 1e-8f, float weight_decay = 0.01f)
        : params_(std::move(params)), lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps), wd_(weight_decay)
    {
        m_.reserve(params_.size());
        v_.reserve(params_.size());
        for (Tensor *p : params_)
        {
            m_.push_back(Tensor::zeros(p->shape()));
            v_.push_back(Tensor::zeros(p->shape()));
        }
    }

    void set_lr(float lr) { lr_ = lr; }

    void step()
    {
        t_++;
        const float bc1 = 1.0f - std::pow(beta1_, (float) t_);
        const float bc2 = 1.0f - std::pow(beta2_, (float) t_);

        for (size_t i = 0; i < params_.size(); i++)
        {
            const Tensor g = params_[i]->grad();
            if (!g.defined())
                continue;

            const float *gd = g.data();
            float *p = params_[i]->data();
            float *m = m_[i].data();
            float *v = v_[i].data();

            // Only matrices decay
            const float wd = params_[i]->ndim() >= 2 ? wd_ : 0.0f;

            for (size_t j = 0, n = params_[i]->numel(); j < n; j++)
            {
                m[j] = beta1_ * m[j] + (1 - beta1_) * gd[j];
                v[j] = beta2_ * v[j] + (1 - beta2_) * gd[j] * gd[j];

                const float m_hat = m[j] / bc1;
                const float v_hat = v[j] / bc2;

                p[j] -= lr_ * wd * p[j];
                p[j] -= lr_ * m_hat / (std::sqrt(v_hat) + eps_);
            }
        }
    }

private:
    vector<Tensor *> params_;
    vector<Tensor> m_, v_;
    float lr_, beta1_, beta2_, eps_, wd_;
    size_t t_ = 0;
};