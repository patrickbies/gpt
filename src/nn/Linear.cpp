#include "Linear.h"

Linear::Linear(size_t in_features, size_t out_features)
    : weight_(Tensor::randn({out_features, in_features}) * 0.02f),
      bias_(Tensor::zeros({out_features}))
{
    weight_.requires_grad();
    bias_.requires_grad();
}

Tensor Linear::forward(const Tensor& x) const
{
    return x.matmul(weight_.transpose(-1, -2)) + bias_;
}

void Linear::collect_parameters(std::vector<Tensor*>& out)
{
    out.push_back(&weight_);
    out.push_back(&bias_);
}