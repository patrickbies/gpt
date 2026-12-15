#pragma once

#include "nn/Module.h"
#include "nn/layers/Embedding.h"
#include "nn/layers/MHA.h"
#include "nn/layers/RMSNorm.h"
#include "nn/layers/SwiGLU.h"

using namespace std;

class TransformerBlock : public Module
{
public:
    TransformerBlock(size_t heads, size_t dim, size_t hidden) : norm1_(dim),
                                                                norm2_(dim),
                                                                mha_(heads, dim),
                                                                mlp_(dim, hidden)
    {
    }

    Tensor forward(const Tensor &X) override
    {
        // x is output from embedding step or output from previous transformer block
        Tensor Xbar = norm1_.forward(X);
        Tensor Y = mha_.forward(Xbar) + X;
        Tensor Ybar = norm2_.forward(Y);
        Tensor Z = mlp_.forward(Ybar) + Y;

        return Z;
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        norm1_.collect_parameters(out);
        mha_.collect_parameters(out);
        norm2_.collect_parameters(out);
        mlp_.collect_parameters(out);
    }

private:
    RMSNorm norm1_, norm2_;
    MHA mha_;
    SwiGLU mlp_;
};