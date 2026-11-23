#pragma once

#include "../math/Tensor.h"
#include <vector>

class Module {
public:
    virtual ~Module() = default;

    virtual Tensor forward(const Tensor& x) = 0;

    virtual void collect_parameters(std::vector<Tensor*>& out) = 0;

    std::vector<Tensor*> parameters()
    {
        std::vector<Tensor*> result;
        collect_parameters(result);
        return result;
    }

    void zero_grad()
    {
        for (Tensor* p : parameters())
            p->zero_grad();
    }
};