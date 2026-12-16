#pragma once

#include "math/Tensor.h"
#include <cmath>
#include <utility>

inline Tensor rope_table(size_t n, size_t d, float (*f)(float))
{
    vector<float> v(n * d);
    for (size_t p = 0; p < n; p++)
        for (size_t i = 0; i < d / 2; i++)
            v[p * d + 2 * i] = v[p * d + 2 * i + 1] = f(p * powf(1e4f, -2.0f * i / d));
    return Tensor({n, d}, v);
}

inline Tensor rope(const Tensor &x, const Tensor &cos_t, const Tensor &sin_t)
{
    Shape pairs = x.shape();
    pairs.back() /= 2;
    pairs.push_back(2);
    const Tensor J({2, 2}, {0, 1, -1, 0});

    return x * cos_t + x.reshape(pairs).matmul(J).reshape(x.shape()) * sin_t;
}

inline Tensor causal_mask(size_t n)
{
    vector<float> v(n * n, 0.0f);
    for (size_t i = 0; i < n; i++)
        for (size_t j = i + 1; j < n; j++)
            v[i * n + j] = -INFINITY;
    return Tensor({n, n}, v);
}

inline Tensor one_hot(const Tensor &ids, size_t n)
{
    size_t N = ids.numel();
    const Tensor flat = ids.reshape({N});
    Tensor out = Tensor::zeros({N, n});

    for (size_t i = 0; i < N; i++)
    {
        out.at({i, size_t(flat.at({i}))}) = 1;
    }

    vector<size_t> ns = ids.shape();
    ns.push_back(n);
    return out.reshape(ns);
}

inline Tensor cross_entropy(const Tensor &logits, const Tensor &targets)
{
    Tensor m = logits.max(-1, true).detach();
    Tensor lse = (logits - m).exp().sum(-1, true).log() + m;
    Tensor logp = logits - lse;

    return -(logp * one_hot(targets, logp.shape().back())).sum() / float(targets.numel());
}

inline float clip_grad_norm(const vector<Tensor *> &params, float max_norm)
{
    vector<Tensor> grads;
    double sq = 0;

    for (Tensor *p : params)
    {
        Tensor g = p->grad();
        if (!g.defined())
            continue;

        const float *v = as_const(g).data();
        for (size_t i = 0, n = g.numel(); i < n; i++)
            sq += double(v[i]) * v[i];
        grads.push_back(g);
    }

    float norm = float(sqrt(sq));
    if (norm > max_norm)
    {
        float scale = max_norm / norm;
        for (Tensor &g : grads)
        {
            float *v = g.data();
            for (size_t i = 0, n = g.numel(); i < n; i++)
                v[i] *= scale;
        }
    }

    return norm;
}

