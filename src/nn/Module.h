#pragma once

#include "math/Tensor.h"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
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

    void save(const std::string& path)
    {
        std::vector<Tensor*> params = parameters();
        std::string tmp = path + ".tmp";
        std::ofstream out(tmp, std::ios::binary);
        if (!out)
            throw std::runtime_error("cannot write " + tmp);

        auto put = [&](uint64_t x) { out.write(reinterpret_cast<const char*>(&x), sizeof x); };
        out.write(CHECKPOINT_TAG, 4);
        put(params.size());
        for (const Tensor* p : params)
        {
            put(p->ndim());
            for (size_t d : p->shape())
                put(d);
            out.write(reinterpret_cast<const char*>(p->data()), std::streamsize(p->numel() * sizeof(float)));
        }

        out.close();
        if (!out)
            throw std::runtime_error("failed writing " + tmp);
        std::filesystem::rename(tmp, path);
    }

    // Reads a file written by save() into the parameters. Every shape must match this module's, and no
    // parameter changes unless the whole file reads cleanly.
    void load(const std::string& path)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            throw std::runtime_error("cannot open " + path);

        auto get = [&]
        {
            uint64_t x = 0;
            in.read(reinterpret_cast<char*>(&x), sizeof x);
            if (!in)
                throw std::runtime_error(path + " is truncated");
            return x;
        };
        auto mismatch = [&] { return std::runtime_error(path + " does not match this model's parameters"); };

        char tag[4];
        in.read(tag, 4);
        if (!in || std::string(tag, 4) != CHECKPOINT_TAG)
            throw std::runtime_error(path + " is not a checkpoint");

        std::vector<Tensor*> params = parameters();
        if (get() != params.size())
            throw mismatch();

        std::vector<std::vector<float>> values;
        for (const Tensor* p : params)
        {
            if (get() != p->ndim())
                throw mismatch();
            for (size_t d : p->shape())
                if (get() != d)
                    throw mismatch();

            values.emplace_back(p->numel());
            in.read(reinterpret_cast<char*>(values.back().data()), std::streamsize(p->numel() * sizeof(float)));
            if (!in)
                throw std::runtime_error(path + " is truncated");
        }
        if (in.peek() != std::ifstream::traits_type::eof())
            throw mismatch();

        for (size_t i = 0; i < params.size(); i++)
            std::copy(values[i].begin(), values[i].end(), params[i]->data());
    }

private:
    static constexpr char CHECKPOINT_TAG[] = "GPTW";
};
