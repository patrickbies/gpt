#pragma once

#include "nn/Module.h"
#include "nn/functional.h"
#include <cmath>

class MHA : public Module
{
public:
    MHA(size_t heads, size_t dim) : Qw(Tensor::randn({dim, dim}) * sqrt(1.0f / dim)),
                                    Kw(Tensor::randn({dim, dim}) * sqrt(1.0f / dim)),
                                    Vw(Tensor::randn({dim, dim}) * sqrt(1.0f / dim)),
                                    Qb(Tensor::zeros({dim})),
                                    Kb(Tensor::zeros({dim})),
                                    Vb(Tensor::zeros({dim})),
                                    Wo(Tensor::randn({dim, dim}) * sqrt(1.0f / dim)),
                                    Bo(Tensor::zeros({dim})),
                                    heads_(heads),
                                    dim_(dim)
    {
        Qw.requires_grad();
        Qb.requires_grad();
        Kw.requires_grad();
        Kb.requires_grad();
        Vw.requires_grad();
        Vb.requires_grad();
        Wo.requires_grad();
        Bo.requires_grad();
    }

    Tensor forward(const Tensor &x) override
    {
        Tensor Q = x.matmul(Qw) + Qb;
        Tensor K = x.matmul(Kw) + Kb;
        Tensor V = x.matmul(Vw) + Vb;

        size_t d = dim_ / heads_;
        Shape s = x.shape();
        s.back() = heads_;
        s.push_back(d);

        Q = Q.reshape(s).transpose(-3, -2); // {B, heads_, n, d}
        K = K.reshape(s).transpose(-3, -2);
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

        Q = rope(Q, cos_, sin_);
        K = rope(K, cos_, sin_);

        Tensor A = (Q.matmul(K.transpose(-1, -2)) / sqrtf(d) + mask_).softmax(-1);

        Tensor out = A.matmul(V).transpose(-3, -2).reshape(x.shape());
        return out.matmul(Wo) + Bo;
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        out.insert(out.end(), {&Qw, &Qb, &Kw, &Kb, &Vw, &Vb, &Wo, &Bo});
    }

private:
    Tensor Qw, Kw, Vw, Qb, Kb, Vb, Wo, Bo;
    size_t heads_, dim_;
    Tensor cos_, sin_;
    Tensor mask_;
};