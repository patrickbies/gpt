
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

    // Indexing. Non-const at() counts as an in-place write, even when the caller only reads.
    float &at(initializer_list<size_t> indices);
    const float &at(initializer_list<size_t> indices) const;

    // The numel() values of a contiguous tensor in row-major order; throws if it is not contiguous.
    // Like at(), non-const data() counts as an in-place write.
    float *data();
    const float *data() const;

    // The value of a one-element tensor, such as a loss.
    float item() const;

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
    Tensor relu() const;
    Tensor silu() const;

    // Reductions
    Tensor max(int dim, bool keepdim = false) const;

    // Normalization
    Tensor softmax(int dim = -1) const;

    // Rotary position embedding over the last two dims {n, d}
    Tensor rope(const Tensor &cos, const Tensor &sin) const;

private:
    // Broadcasting elementwise op shared by + - * /
    template <class F>
    Tensor zip(const Tensor &rhs, F op) const;

    // Elementwise op on one tensor; the result is contiguous.
    template <class F>
    Tensor map(F op) const;

    // A tensor kept for backward, throws if it was written in place after being saved.
    struct Saved;

    // Attaches a graph node to `out` if grad mode is on and any input requires grad.
    static Tensor record(Tensor out, vector<Tensor> inputs,
                         function<vector<Tensor>(const Tensor &)> backward);

    std::shared_ptr<std::vector<float>> storage_;
    std::shared_ptr<size_t> version_;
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