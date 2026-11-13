#pragma once

#include "nn/Module.h"

class Linear : public Module {
public:
    Linear(size_t in_features, size_t out_features);

    Tensor forward(const Tensor& x) const;

    void collect_parameters(vector<Tensor*>& out) override;

private:
    Tensor weight_;
    Tensor bias_;
};