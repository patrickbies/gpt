#pragma once

#include "math/Tensor.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

class Muon
{
public:
    Muon(vector<Tensor *> params, float lr = 0.02f, float momentum = 0.95f, size_t ns_steps = 5,
         float weight_decay = 0.0f)
        : params_(std::move(params)), lr_(lr), momentum_(momentum), wd_(weight_decay), ns_steps_(ns_steps)
    {
        bufs_.reserve(params_.size());
        for (Tensor *p : params_)
        {
            if (p->ndim() != 2)
                throw invalid_argument("Muon only updates 2-D weight matrices");
            bufs_.push_back(Tensor::zeros(p->shape()));
        }
    }

    void set_lr(float lr) { lr_ = lr; }

    void step()
    {
        NoGrad no_grad;

        for (size_t i = 0; i < params_.size(); i++)
        {
            const Tensor g = params_[i]->grad();
            if (!g.defined())
                continue;

            Tensor update = Tensor::zeros(g.shape());
            const float *gd = g.data();
            float *buf = bufs_[i].data();
            float *u = update.data();
            for (size_t j = 0, n = g.numel(); j < n; j++)
            {
                buf[j] = momentum_ * buf[j] + (1 - momentum_) * gd[j];
                u[j] = momentum_ * buf[j] + (1 - momentum_) * gd[j];
            }

            update = orthogonalize(update, ns_steps_);

            const Shape &s = params_[i]->shape();
            const float step_size = lr_ * std::sqrt(std::max(1.0f, float(s[1]) / float(s[0])));
            const float keep = 1.0f - lr_ * wd_;

            float *p = params_[i]->data();
            const float *o = update.data();
            for (size_t j = 0, n = params_[i]->numel(); j < n; j++)
                p[j] = keep * p[j] - step_size * o[j];
        }
    }

    // this whole thing is like a SVD approx. for PQ^T (PΣQ^T) shout out mat3341
    static Tensor orthogonalize(const Tensor &G, size_t steps)
    {
        constexpr float a = 3.4445f, b = -4.7750f, c = 2.0315f;

        const bool tall = G.shape()[0] > G.shape()[1];
        Tensor X = tall ? G.transpose(0, 1) : G;

        // even has a frobenius norm
        X = X / ((X * X).sum().sqrt() + 1e-7f);

        for (size_t k = 0; k < steps; k++)
        {
            Tensor A = X.matmul(X.transpose(0, 1));
            Tensor B = b * A + c * A.matmul(A);
            X = a * X + B.matmul(X);
        }

        return tall ? X.transpose(0, 1).contiguous() : X;
    }

private:
    vector<Tensor *> params_;
    vector<Tensor> bufs_;
    float lr_, momentum_, wd_;
    size_t ns_steps_;
};
