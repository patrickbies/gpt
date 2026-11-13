
#pragma once

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <memory>
#include <vector>

using namespace std;

using Shape = vector<size_t>;

struct Node;

class Tensor
{
public:
    // Construction
    Tensor() = default;
    explicit Tensor(const Shape &shape);
    Tensor(const Shape &shape, const vector<float> &values);

    static Tensor zeros(const Shape &shape);
    static Tensor ones(const Shape &shape);
    static Tensor randn(const Shape &shape);

    // Metadata
    const Shape &shape() const noexcept;
    std::size_t ndim() const noexcept;
    std::size_t numel() const;
    bool is_contiguous() const noexcept;
    bool defined() const noexcept;

    // Indexing
    float &at(initializer_list<size_t> indices);
    const float &at(initializer_list<size_t> indices) const;

    // Views / copies
    Tensor reshape(const Shape &shape) const;
    Tensor transpose(int dim1, int dim2) const;
    Tensor contiguous() const;
    Tensor clone() const;

    // Elementwise arithmetic (with broadcasting)
    Tensor operator+(const Tensor &rhs) const;
    Tensor operator-(const Tensor &rhs) const;
    Tensor operator*(const Tensor &rhs) const;
    Tensor operator/(const Tensor &rhs) const;
    Tensor operator-() const;

    // Scalar arithmetic
    Tensor operator+(float scalar) const;
    Tensor operator-(float scalar) const;
    Tensor operator*(float scalar) const;
    Tensor operator/(float scalar) const;

    // Linear algebra
    Tensor matmul(const Tensor &rhs) const;

    // Reductions
    Tensor sum() const;
    Tensor sum(int dim, bool keepdim = false) const;
    Tensor mean(int dim, bool keepdim = false) const;

    // grad() is kept for leaves only, backward() seeds with ones:
    Tensor &requires_grad();
    Tensor grad() const;
    void backward();
    void zero_grad();
    Tensor detach() const;

    // Elementwise mathematical operations
    Tensor exp() const;
    Tensor log() const;
    Tensor sqrt() const;
    Tensor pow(float exponent) const;
    Tensor tanh() const;

    // Reductions
    Tensor max(int dim, bool keepdim = false) const;

    // Normalization
    Tensor softmax(int dim = -1) const;

private:
    // Broadcasting elementwise op shared by + - * /
    template <class F>
    Tensor zip(const Tensor &rhs, F op) const;

    // Attaches a graph node to `out` if grad mode is on and any input requires grad.
    static Tensor record(Tensor out, vector<Tensor> inputs,
                         function<vector<Tensor>(const Tensor &)> backward);

    std::shared_ptr<std::vector<float>> storage_;
    std::shared_ptr<Node> node_;
    Shape shape_;
    Shape strides_;
    std::size_t offset_ = 0;
};

// Scalar on the left
Tensor operator+(float scalar, const Tensor &tensor);
Tensor operator-(float scalar, const Tensor &tensor);
Tensor operator*(float scalar, const Tensor &tensor);
Tensor operator/(float scalar, const Tensor &tensor);

struct NoGrad
{
    NoGrad();
    ~NoGrad();

private:
    bool prev_;
};

struct Node
{
    Tensor grad;
    vector<Tensor> inputs;
    function<vector<Tensor>(const Tensor &g)> backward;
};