#pragma once

#include "nn/Module.h"
#include "nn/functional.h"

class Embedding : public Module
{
public:
    Embedding(size_t vocab_size, size_t dim)
        : embedding_(Tensor::randn({vocab_size, dim}))
    {
        embedding_.requires_grad();
    }

    Tensor forward(const Tensor &ids) override
    {
        return one_hot(ids, embedding_.shape()[0]).matmul(embedding_);
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        out.push_back(&embedding_);
    }

private:
    Tensor embedding_;
};