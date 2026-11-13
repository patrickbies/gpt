#include "Tensor.h"
#include "Random.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>

static size_t product(const Shape &shape)
{
    size_t n = 1;
    for (size_t d : shape)
        n *= d;
    return n;
}

static Shape contiguous_strides(const Shape &shape)
{
    Shape strides(shape.size());
    size_t count = 1;

    for (size_t i = shape.size(); i > 0; i--)
    {
        strides[i - 1] = count;
        count *= shape[i - 1];
    }

    return strides;
}

// Python-style dim: -1 is the last dimension.
static size_t normalize_dim(int dim, size_t ndim)
{
    int n = int(ndim);
    if (dim < -n || dim >= n)
        throw out_of_range("Dimension out of range");
    return size_t(dim < 0 ? dim + n : dim);
}

// NumPy broadcasting: align shapes on the right; each pair must match or contain a 1.
static Shape broadcast_shapes(const Shape &a, const Shape &b)
{
    Shape out(max(a.size(), b.size()));

    for (size_t i = 0; i < out.size(); i++)
    {
        size_t da = i < a.size() ? a[a.size() - 1 - i] : 1;
        size_t db = i < b.size() ? b[b.size() - 1 - i] : 1;

        if (da != db && da != 1 && db != 1)
            throw invalid_argument("Shapes cannot be broadcast together");

        out[out.size() - 1 - i] = da == 1 ? db : da;
    }

    return out;
}

// Strides that read a tensor of `shape` as if it had shape `out`: broadcast dims get stride 0.
// Only the first shape.size() entries of `strides` are read.
static Shape broadcast_strides(const Shape &shape, const Shape &strides, const Shape &out)
{
    Shape result(out.size(), 0);
    size_t lead = out.size() - shape.size();

    for (size_t i = 0; i < shape.size(); i++)
        if (shape[i] != 1)
            result[lead + i] = strides[i];

    return result;
}

// Visits every index of `shape` in row-major order, calling f(i, pa, pb) where i is the flat
// index and pa / pb are storage positions under strides sa / sb.
template <class F>
static void walk(const Shape &shape, const Shape &sa, size_t pa, const Shape &sb, size_t pb, F f)
{
    vector<size_t> idx(shape.size(), 0);
    size_t n = product(shape);

    for (size_t i = 0; i < n; i++)
    {
        f(i, pa, pb);

        for (size_t d = shape.size(); d-- > 0;)
        {
            pa += sa[d];
            pb += sb[d];
            if (++idx[d] < shape[d])
                break;
            pa -= sa[d] * shape[d];
            pb -= sb[d] * shape[d];
            idx[d] = 0;
        }
    }
}

Tensor::Tensor(const Shape &shape)
    : storage_(make_shared<vector<float>>(product(shape))), shape_(shape), strides_(contiguous_strides(shape))
{
}

Tensor::Tensor(const Shape &shape, const vector<float> &values)
    : Tensor(shape)
{
    if (values.size() != storage_->size())
        throw invalid_argument("Values size does not match tensor shape");

    *storage_ = values;
}

Tensor Tensor::zeros(const Shape &shape)
{
    return Tensor(shape);
}

Tensor Tensor::ones(const Shape &shape)
{
    Tensor e = Tensor(shape);
    for (auto &a : *e.storage_)
        a = 1;
    return e;
}

Tensor Tensor::randn(const Shape &shape)
{
    Tensor e = Tensor(shape);
    normal_distribution<float> dist(0.0f, 1.0f);
    for (auto &a : *e.storage_)
        a = dist(Random::engine());
    return e;
}

const Shape &Tensor::shape() const noexcept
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

    return product(shape_);
}

bool Tensor::is_contiguous() const noexcept
{
    if (!defined())
        return false;

    size_t expected = 1;

    for (size_t i = shape_.size(); i > 0; i--)
    {
        size_t j = i - 1;

        if (shape_[j] == 0)
            return true;
        if (shape_[j] == 1)
            continue;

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

const float &Tensor::at(initializer_list<size_t> indices) const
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

float &Tensor::at(initializer_list<size_t> indices)
{
    return const_cast<float &>(
        as_const(*this).at(indices));
}

// Views / copies

// Shares storage when already contiguous, like PyTorch; otherwise copies first.
Tensor Tensor::reshape(const Shape &shape) const
{
    if (product(shape) != numel())
        throw invalid_argument("Reshape does not preserve number of elements");

    Tensor out = contiguous();
    out.shape_ = shape;
    out.strides_ = contiguous_strides(shape);
    return out;
}

Tensor Tensor::transpose(int dim1, int dim2) const
{
    size_t a = normalize_dim(dim1, ndim());
    size_t b = normalize_dim(dim2, ndim());

    Tensor out = *this;
    swap(out.shape_[a], out.shape_[b]);
    swap(out.strides_[a], out.strides_[b]);
    return out;
}

Tensor Tensor::contiguous() const
{
    return is_contiguous() ? *this : clone();
}

Tensor Tensor::clone() const
{
    if (!defined())
        throw logic_error("Undefined tensor");

    Tensor out(shape_);
    float *dst = out.storage_->data();
    const float *src = storage_->data();

    walk(shape_, strides_, offset_, out.strides_, 0,
         [&](size_t i, size_t p, size_t) { dst[i] = src[p]; });

    return out;
}

// Elementwise arithmetic

template <class F>
Tensor Tensor::zip(const Tensor &rhs, F op) const
{
    if (!defined() || !rhs.defined())
        throw logic_error("Undefined tensor");

    Shape shape = broadcast_shapes(shape_, rhs.shape_);
    Tensor out(shape);
    float *dst = out.storage_->data();
    const float *a = storage_->data();
    const float *b = rhs.storage_->data();

    walk(shape, broadcast_strides(shape_, strides_, shape), offset_,
         broadcast_strides(rhs.shape_, rhs.strides_, shape), rhs.offset_,
         [&](size_t i, size_t pa, size_t pb) { dst[i] = op(a[pa], b[pb]); });

    return out;
}

Tensor Tensor::operator+(const Tensor &rhs) const { return zip(rhs, plus<float>()); }
Tensor Tensor::operator-(const Tensor &rhs) const { return zip(rhs, minus<float>()); }
Tensor Tensor::operator*(const Tensor &rhs) const { return zip(rhs, multiplies<float>()); }
Tensor Tensor::operator/(const Tensor &rhs) const { return zip(rhs, divides<float>()); }
Tensor Tensor::operator-() const { return *this * -1.0f; }

// Scalars are 0-d tensors, which broadcast against any shape.
Tensor Tensor::operator+(float scalar) const { return *this + Tensor(Shape{}, {scalar}); }
Tensor Tensor::operator-(float scalar) const { return *this - Tensor(Shape{}, {scalar}); }
Tensor Tensor::operator*(float scalar) const { return *this * Tensor(Shape{}, {scalar}); }
Tensor Tensor::operator/(float scalar) const { return *this / Tensor(Shape{}, {scalar}); }

Tensor operator+(float scalar, const Tensor &tensor) { return Tensor(Shape{}, {scalar}) + tensor; }
Tensor operator-(float scalar, const Tensor &tensor) { return Tensor(Shape{}, {scalar}) - tensor; }
Tensor operator*(float scalar, const Tensor &tensor) { return Tensor(Shape{}, {scalar}) * tensor; }
Tensor operator/(float scalar, const Tensor &tensor) { return Tensor(Shape{}, {scalar}) / tensor; }

// Linear algebra

Tensor Tensor::matmul(const Tensor &rhs) const
{
    if (!defined() || !rhs.defined())
        throw logic_error("Undefined tensor");

    if (ndim() < 2 || rhs.ndim() < 2)
        throw invalid_argument("matmul needs tensors with at least 2 dimensions");

    size_t n = shape_[ndim() - 2], k = shape_.back(), m = rhs.shape_.back();
    if (rhs.shape_[rhs.ndim() - 2] != k)
        throw invalid_argument("matmul inner dimensions do not match");

    Shape a_batch(shape_.begin(), shape_.end() - 2);
    Shape b_batch(rhs.shape_.begin(), rhs.shape_.end() - 2);
    Shape batch = broadcast_shapes(a_batch, b_batch);

    Shape out_shape = batch;
    out_shape.push_back(n);
    out_shape.push_back(m);
    Tensor out(out_shape);

    size_t as0 = strides_[ndim() - 2], as1 = strides_.back();
    size_t bs0 = rhs.strides_[rhs.ndim() - 2], bs1 = rhs.strides_.back();
    const float *A = storage_->data();
    const float *B = rhs.storage_->data();
    float *O = out.storage_->data();

    walk(batch, broadcast_strides(a_batch, strides_, batch), offset_,
         broadcast_strides(b_batch, rhs.strides_, batch), rhs.offset_,
         [&](size_t bi, size_t pa, size_t pb)
         {
             float *o = O + bi * n * m;

             for (size_t i = 0; i < n; i++)
                 for (size_t p = 0; p < k; p++)
                 {
                     float av = A[pa + i * as0 + p * as1];
                     const float *b = B + pb + p * bs0;

                     for (size_t j = 0; j < m; j++)
                         o[i * m + j] += av * b[j * bs1];
                 }
         });

    return out;
}

// Reductions

Tensor Tensor::sum() const
{
    Tensor c = contiguous();
    const float *p = c.storage_->data() + c.offset_;
    return Tensor(Shape{}, {accumulate(p, p + c.numel(), 0.0f)});
}

Tensor Tensor::sum(int dim, bool keepdim) const
{
    if (!defined())
        throw logic_error("Undefined tensor");

    size_t d = normalize_dim(dim, ndim());
    Shape kept = shape_;
    kept[d] = 1;

    Tensor out(kept);
    float *dst = out.storage_->data();
    const float *src = storage_->data();

    walk(shape_, strides_, offset_, broadcast_strides(kept, out.strides_, shape_), 0,
         [&](size_t, size_t p, size_t q) { dst[q] += src[p]; });

    if (!keepdim)
        kept.erase(kept.begin() + d);

    return out.reshape(kept);
}

Tensor Tensor::mean(int dim, bool keepdim) const
{
    return sum(dim, keepdim) / float(shape_[normalize_dim(dim, ndim())]);
}
