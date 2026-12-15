#pragma once

#include "../math/Tensor.h"

inline Tensor one_hot(const Tensor &ids, size_t n)
{
    size_t N = ids.numel();
    const Tensor flat = ids.reshape({N});
    Tensor out = Tensor::zeros({N, n});

    for (size_t i = 0; i < N; i++) {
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