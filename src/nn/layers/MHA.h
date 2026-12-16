#pragma once

#include "nn/Module.h"
#include "nn/functional.h"
#include "nn/layers/RMSNorm.h"
#include <cmath>

class MHA : public Module
{
public:
    // out_scale multiplies the init of Wo, the projection that writes into the residual stream.
    MHA(size_t heads, size_t dim, float out_scale) : Qw(Tensor::randn({dim, dim}) * sqrt(1.0f / dim)),
                                                     Kw(Tensor::randn({dim, dim}) * sqrt(1.0f / dim)),
                                                     Vw(Tensor::randn({dim, dim}) * sqrt(1.0f / dim)),
                                                     Wo(Tensor::randn({dim, dim}) * (sqrt(1.0f / dim) * out_scale)),
                                                     q_norm_(dim / heads),
                                                     k_norm_(dim / heads),
                                                     heads_(heads),
                                                     dim_(dim)
    {
        Qw.requires_grad();
        Kw.requires_grad();
        Vw.requires_grad();
        Wo.requires_grad();
    }

    Tensor forward(const Tensor &x) override
    {
        Tensor Q = x.matmul(Qw);
        Tensor K = x.matmul(Kw);
        Tensor V = x.matmul(Vw);

        size_t d = dim_ / heads_;
        Shape s = x.shape();
        s.back() = heads_;
        s.push_back(d);

        // QK-norm: every head's queries and keys get unit RMS, so attention scores can't grow with Qw and Kw;
        // the norms' gains still let attention sharpen.
        Q = q_norm_.forward(Q.reshape(s)).transpose(-3, -2); // {B, heads_, n, d}
        K = k_norm_.forward(K.reshape(s)).transpose(-3, -2);
        V = V.reshape(s).transpose(-3, -2);

        size_t n = x.shape()[x.ndim() - 2];
        if (!cos_.defined() || cos_.shape()[0] != n)
        {
            cos_ = rope_table(n, d, cosf);
            sin_ = rope_table(n, d, sinf);
        }

        if (!mask_.defined() || mask_.shape()[0] != n) 
        {
            mask_ = causal_mask(n);
        }

        Q = Q.rope(cos_, sin_);
        K = K.rope(cos_, sin_);

        Tensor A = (Q.matmul(K.transpose(-1, -2)) / sqrtf(d) + mask_).softmax(-1);

        Tensor out = A.matmul(V).transpose(-3, -2).reshape(x.shape());
        return out.matmul(Wo);
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        out.insert(out.end(), {&Qw, &Kw, &Vw, &Wo});
        q_norm_.collect_parameters(out);
        k_norm_.collect_parameters(out);
    }

private:
    Tensor Qw, Kw, Vw, Wo;
    RMSNorm q_norm_, k_norm_; // over each head's d dims, shared by the heads
    size_t heads_, dim_;
    Tensor cos_, sin_;
    Tensor mask_;
};