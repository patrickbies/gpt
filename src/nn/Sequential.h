#pragma once

#include "nn/Module.h"

using namespace std;

class Sequential : public Module
{
private:
    vector<unique_ptr<Module>> modules_;

public:
    Sequential(vector<unique_ptr<Module>> m)
    {
        for (auto &x : m)
            modules_.push_back(std::move(x));
    }

    void add(unique_ptr<Module> x)
    {
        modules_.push_back(std::move(x));
    }

    Tensor forward(const Tensor& x) override 
    {
        Tensor res = x;
        
        for (auto& module : modules_) 
        {
            res = module->forward(res);
        }

        return res;
    }

    void collect_parameters(vector<Tensor *> &out) override
    {
        for (auto& module : modules_) 
        {
            module->collect_parameters(out);
        }
    }
};