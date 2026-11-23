#pragma once

#include "../Module.h"

enum class ActivationFunction
{
    relu,
    tanh
};

class Activation : public Module
{
public:
    explicit Activation(ActivationFunction function) : function_(function) {}
    Tensor forward(const Tensor &x) override
    {
        switch (function_)
        {
        case ActivationFunction::relu:
            return x.relu();
        case ActivationFunction::tanh:
            return x.tanh();
        }
        return x;
    }

    void collect_parameters(vector<Tensor *> &) override {}

private:
    ActivationFunction function_;
};
