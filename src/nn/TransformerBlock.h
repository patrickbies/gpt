#pragma once

#include "nn/Module.h"
#include "nn/layers/MHA.h"
#include "nn/layers/RMSNorm.h"
#include "nn/layers/SwiGLU.h"
#include <cmath>

using namespace std;

class TransformerBlock : public Module
{
public:
    // layers is the model's total block count, which sets the init scale of the residual projections.
    TransformerBlock(size_t heads, size_t dim, size_t hidden, size_t layers)
        : norm1_(dim),
          norm2_(dim),
          mha_(heads, dim, residual_scale(layers)),
          mlp_(dim, hidden, residual_scale(layers))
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
    static float residual_scale(size_t layers) { return 1.0f / sqrtf(2.0f * float(layers)); }

    RMSNorm norm1_, norm2_;
    MHA mha_;
    SwiGLU mlp_;
};