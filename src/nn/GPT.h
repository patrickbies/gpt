#pragma once

#include "nn/Module.h"
#include "nn/TransformerBlock.h"
#include "nn/layers/Embedding.h"
#include "nn/layers/RMSNorm.h"
#include <stdexcept>

class GPT : public Module
{
public:
    GPT(size_t vocab, size_t dim, size_t heads, size_t hidden, size_t layers)
        : embed_(vocab, dim),
          norm_(dim)
    {
        blocks_.reserve(layers);
        for (size_t i = 0; i < layers; i++)
            blocks_.emplace_back(heads, dim, hidden, layers);
    }

    Tensor forward(const Tensor &ids) override
    {
        Tensor X = embed_.forward(ids);
        for (auto &block : blocks_)
            X = block.forward(X);
        X = norm_.forward(X);

        Tensor logits = X.matmul(embed_.weight().transpose(0, 1));
        return logits;
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        embed_.collect_parameters(out);
        for (auto &block : blocks_)
            block.collect_parameters(out);
        norm_.collect_parameters(out);
    }

    const Tensor &embedding() const { return embed_.weight(); }

private:
    Embedding embed_;
    vector<TransformerBlock> blocks_;
    RMSNorm norm_;
};
