
#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <vector>

using namespace std;

using Shape = vector<size_t>;

class Tensor {
public:
    // Construction
    Tensor() = default;
    explicit Tensor(const Shape& shape);
    Tensor(const Shape& shape, const vector<float>& values);

    static Tensor zeros(const Shape& shape);
    static Tensor ones(const Shape& shape);
    static Tensor randn(const Shape& shape);

    // Metadata
    const Shape& shape() const noexcept;
    std::size_t ndim() const noexcept;
    std::size_t numel() const;
    bool is_contiguous() const noexcept;
    bool defined() const noexcept;

    // Indexing
    float& at(initializer_list<size_t> indices);
    const float& at(initializer_list<size_t> indices) const;

    // Views / copies
    Tensor reshape(const Shape& shape) const;
    Tensor transpose(int dim1, int dim2) const;
    Tensor contiguous() const;
    Tensor clone() const;

    // Elementwise arithmetic (with broadcasting)
    Tensor operator+(const Tensor& rhs) const;
    Tensor operator-(const Tensor& rhs) const;
    Tensor operator*(const Tensor& rhs) const;
    Tensor operator/(const Tensor& rhs) const;
    Tensor operator-() const;

    // Scalar arithmetic
    Tensor operator+(float scalar) const;
    Tensor operator-(float scalar) const;
    Tensor operator*(float scalar) const;
    Tensor operator/(float scalar) const;

    // Linear algebra
    Tensor matmul(const Tensor& rhs) const;

    // Reductions
    Tensor sum() const;
    Tensor sum(int dim, bool keepdim = false) const;
    Tensor mean(int dim, bool keepdim = false) const;

private:
    // Broadcasting elementwise op shared by + - * /
    template <class F>
    Tensor zip(const Tensor& rhs, F op) const;

    std::shared_ptr<std::vector<float>> storage_;
    Shape shape_;
    Shape strides_;
    std::size_t offset_ = 0;
};

// Scalar on the left
Tensor operator+(float scalar, const Tensor& tensor);
Tensor operator-(float scalar, const Tensor& tensor);
Tensor operator*(float scalar, const Tensor& tensor);
Tensor operator/(float scalar, const Tensor& tensor);
