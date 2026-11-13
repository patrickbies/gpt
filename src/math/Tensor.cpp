#include "Tensor.h"
#include "Random.h"

#include <stdexcept>
#include <utility>

Tensor::Tensor(const Shape& shape)
    : shape_(shape), strides_(shape.size())
{
    size_t count = 1;

    for (size_t i = shape.size(); i > 0; i--)
    {
        strides_[i - 1] = count;
        count *= shape[i - 1];
    }

    storage_ = make_shared<vector<float>>(count);
}

Tensor::Tensor(const Shape& shape, const vector<float>& values)
    : Tensor(shape)
{
    if (values.size() != storage_->size())
        throw invalid_argument("Values size does not match tensor shape");

    *storage_ = values;
}

Tensor Tensor::zeros(const Shape& shape) 
{
    return Tensor(shape);
}

Tensor Tensor::ones(const Shape& shape)
{
    Tensor e = Tensor(shape);
    for (auto& a : *e.storage_) a = 1;
    return e;
}

Tensor Tensor::randn(const Shape& shape)
{
    Tensor e = Tensor(shape);
    normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& a : *e.storage_) a = dist(Random::engine());
    return e;
}


const Shape& Tensor::shape() const noexcept
{  
    return shape_;
}

std::size_t Tensor::ndim() const noexcept 
{
    return shape_.size();
}

std::size_t Tensor::numel() const
{
    if (!defined())
        throw logic_error("Undefined tensor");

    size_t n = 1;
    for (size_t d : shape_)
        n *= d;

    return n;
}

bool Tensor::is_contiguous() const noexcept 
{
    if (!defined()) return false;

    size_t expected = 1;

    for (size_t i = shape_.size(); i > 0; i--)
    {
        size_t j = i - 1;

        if (shape_[j] == 0) return true;
        if (shape_[j] == 1) continue;

        if (strides_[j] != expected)
            return false;

        expected *= shape_[j];
    }

    return true;
}

bool Tensor::defined() const noexcept
{
    return storage_ != nullptr;
}

const float& Tensor::at(initializer_list<size_t> indices) const
{
    if (!defined())
        throw logic_error("Undefined tensor");

    if (indices.size() != shape_.size())
        throw invalid_argument("Number of indices does not match tensor rank");

    size_t pos = offset_;
    size_t dim = 0;

    for (size_t i : indices)
    {
        if (i >= shape_[dim])
            throw out_of_range("Tensor index out of range");

        pos += i * strides_[dim++];
    }

    return (*storage_)[pos];
}

float& Tensor::at(initializer_list<size_t> indices)
{
    return const_cast<float&>(
        as_const(*this).at(indices)
    );
}
