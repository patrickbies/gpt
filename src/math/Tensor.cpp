#include "math/Tensor.h"
#include "math/Random.h"

#include <Accelerate/Accelerate.h> // cblas_sgemm for matmul
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_set>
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

// Visits every index of `full_shape` in row-major order, calling f(i, pa, pb) where i is the flat
// index and pa / pb are storage positions under strides full_sa / full_sb.
template <class F>
static void walk(const Shape &full_shape, const Shape &full_sa, size_t pa, const Shape &full_sb, size_t pb, F f)
{
    size_t n = product(full_shape);
    if (n == 0)
        return;

    Shape shape, sa, sb;
    for (size_t d = 0; d < full_shape.size(); d++)
    {
        size_t len = full_shape[d];
        if (len == 1)
            continue;

        bool merges = !shape.empty() && sa.back() == full_sa[d] * len && sb.back() == full_sb[d] * len;
        if (merges)
        {
            shape.back() *= len;
            sa.back() = full_sa[d];
            sb.back() = full_sb[d];
        }
        else
        {
            shape.push_back(len);
            sa.push_back(full_sa[d]);
            sb.push_back(full_sb[d]);
        }
    }

    if (shape.empty()) // a single element
    {
        f(0, pa, pb);
        return;
    }

    size_t outer = shape.size() - 1;
    size_t row = shape[outer], ra = sa[outer], rb = sb[outer];
    vector<size_t> idx(outer, 0);

    for (size_t i = 0; i < n; i += row)
    {
        if (ra == 1 && rb == 1)
            for (size_t j = 0; j < row; j++)
                f(i + j, pa + j, pb + j);
        else if (ra == 1 && rb == 0)
            for (size_t j = 0; j < row; j++)
                f(i + j, pa + j, pb);
        else if (ra == 0 && rb == 1)
            for (size_t j = 0; j < row; j++)
                f(i + j, pa, pb + j);
        else
            for (size_t j = 0; j < row; j++)
                f(i + j, pa + j * ra, pb + j * rb);

        for (size_t d = outer; d-- > 0;)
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

struct Tensor::Saved
{
    Tensor t;
    size_t version;

    Saved(const Tensor &t) : t(t), version(*t.version_) {}

    const Tensor &get() const
    {
        if (*t.version_ != version)
            throw logic_error("backward(): a tensor it needs was modified in place after the forward pass "
                              "(non-const at() counts as a write; read through a const Tensor)");
        return t;
    }
};

Tensor::Tensor(const Shape &shape)
    : storage_(make_shared<vector<float>>(product(shape))), version_(make_shared<size_t>(0)), shape_(shape),
      strides_(contiguous_strides(shape))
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
    float &x = const_cast<float &>(as_const(*this).at(indices));
    ++*version_;
    return x;
}

const float *Tensor::data() const
{
    if (!defined())
        throw logic_error("Undefined tensor");

    if (!is_contiguous())
        throw logic_error("data() needs a contiguous tensor; call contiguous() first");

    return storage_->data() + offset_;
}

float *Tensor::data()
{
    float *p = const_cast<float *>(as_const(*this).data());
    ++*version_;
    return p;
}

float Tensor::item() const
{
    if (numel() != 1)
        throw invalid_argument("item() needs a tensor with exactly one element");

    return (*storage_)[offset_];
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
    return record(out, {*this}, [in = shape_](const Tensor &g) { return vector{g.reshape(in)}; });
}

Tensor Tensor::transpose(int dim1, int dim2) const
{
    size_t a = normalize_dim(dim1, ndim());
    size_t b = normalize_dim(dim2, ndim());

    Tensor out = *this;
    swap(out.shape_[a], out.shape_[b]);
    swap(out.strides_[a], out.strides_[b]);
    return record(out, {*this}, [dim1, dim2](const Tensor &g) { return vector{g.transpose(dim1, dim2)}; });
}

Tensor Tensor::contiguous() const
{
    return is_contiguous() ? *this : clone();
}

template <class F>
Tensor Tensor::map(F op) const
{
    if (!defined())
        throw logic_error("Undefined tensor");

    Tensor out(shape_);
    float *dst = out.storage_->data();
    const float *src = storage_->data();

    walk(shape_, strides_, offset_, out.strides_, 0,
         [&](size_t i, size_t p, size_t) { dst[i] = op(src[p]); });

    return out;
}

Tensor Tensor::clone() const
{
    return record(map([](float x) { return x; }), {*this}, [](const Tensor &g) { return vector{g}; });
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

// Grads come back in the broadcast shape; backward() sums them down to each input's shape.
Tensor Tensor::operator+(const Tensor &rhs) const
{
    return record(zip(rhs, plus<float>()), {*this, rhs}, [](const Tensor &g) { return vector{g, g}; });
}

Tensor Tensor::operator-(const Tensor &rhs) const
{
    return record(zip(rhs, minus<float>()), {*this, rhs}, [](const Tensor &g) { return vector{g, -g}; });
}

Tensor Tensor::operator*(const Tensor &rhs) const
{
    return record(zip(rhs, multiplies<float>()), {*this, rhs},
                  [a = Saved(*this), b = Saved(rhs)](const Tensor &g) { return vector{g * b.get(), g * a.get()}; });
}

Tensor Tensor::operator/(const Tensor &rhs) const
{
    return record(zip(rhs, divides<float>()), {*this, rhs},
                  [a = Saved(*this), b = Saved(rhs)](const Tensor &g)
                  {
                      const Tensor &x = a.get(), &y = b.get();
                      return vector{g / y, -g * x / (y * y)};
                  });
}

// Unary minus, scalar ops and mean() are built from the ops above, so they get grads for free.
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

// How cblas_sgemm reads a matrix: row-major (NoTrans) or as the transpose of a row-major one (Trans),
// with `ld` floats between the starts of consecutive stored rows.
struct BlasMatrix
{
    CBLAS_TRANSPOSE trans;
    size_t ld;
};

// Layout of the last two dims (r, c) of a non-empty tensor, if BLAS can read them in place.
// A size-1 dim is never stepped along, so its stride can be anything.
static optional<BlasMatrix> blas_layout(const Shape &shape, const Shape &strides)
{
    size_t r = shape.end()[-2], c = shape.back();
    size_t s0 = strides.end()[-2], s1 = strides.back();

    if ((c == 1 || s1 == 1) && (r == 1 || s0 >= c))
        return BlasMatrix{CblasNoTrans, r == 1 ? c : s0};
    if ((r == 1 || s0 == 1) && (c == 1 || s1 >= r))
        return BlasMatrix{CblasTrans, c == 1 ? r : s1};
    return nullopt;
}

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

    if (out.numel() > 0 && k > 0) // otherwise out is already the (all-zero or empty) answer
    {
        // An operand whose last two dims BLAS can't read in place (e.g. after transpose(0, 2)) is copied.
        Tensor a = *this, b = rhs;
        {
            NoGrad no_grad; // the copies only feed the arithmetic; the graph below records *this and rhs
            if (!blas_layout(a.shape_, a.strides_))
                a = a.clone();
            if (!blas_layout(b.shape_, b.strides_))
                b = b.clone();
        }
        BlasMatrix la = *blas_layout(a.shape_, a.strides_), lb = *blas_layout(b.shape_, b.strides_);

        const float *A = a.storage_->data();
        const float *B = b.storage_->data();
        float *O = out.storage_->data();

        // One sgemm per batch entry: O = A @ B, beta = 0 overwrites O.
        walk(batch, broadcast_strides(a_batch, a.strides_, batch), a.offset_,
             broadcast_strides(b_batch, b.strides_, batch), b.offset_,
             [&](size_t bi, size_t pa, size_t pb)
             {
                 cblas_sgemm(CblasRowMajor, la.trans, lb.trans, n, m, k, 1.0f, A + pa, la.ld, B + pb, lb.ld, 0.0f,
                             O + bi * n * m, m);
             });
    }

    return record(out, {*this, rhs}, [a = Saved(*this), b = Saved(rhs)](const Tensor &g)
                  { return vector{g.matmul(b.get().transpose(-1, -2)), a.get().transpose(-1, -2).matmul(g)}; });
}

// Reductions

Tensor Tensor::sum() const
{
    Tensor c = contiguous();
    const float *p = c.storage_->data() + c.offset_;
    Tensor out(Shape{}, {accumulate(p, p + c.numel(), 0.0f)});
    return record(out, {*this}, [in = shape_](const Tensor &g) { return vector{zeros(in) + g}; });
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

    Shape shape = kept;
    if (!keepdim)
        shape.erase(shape.begin() + d);

    return record(out.reshape(shape), {*this}, [in = shape_, kept](const Tensor &g)
                  { return vector{zeros(in) + g.reshape(kept)}; });
}

Tensor Tensor::mean(int dim, bool keepdim) const
{
    size_t n = shape_[normalize_dim(dim, ndim())];
    if (n == 0)
        throw invalid_argument("mean over a zero-sized dimension");

    return sum(dim, keepdim) / float(n);
}

Tensor Tensor::max(int dim, bool keepdim) const
{
    if (!defined())
        throw logic_error("Undefined tensor");

    size_t d = normalize_dim(dim, ndim());
    if (shape_[d] == 0)
        throw invalid_argument("max over a zero-sized dimension");

    Shape kept = shape_;
    kept[d] = 1;

    Tensor out(kept);
    vector<size_t> arg(product(kept), SIZE_MAX); // row-major index in *this of each max
    float *dst = out.storage_->data();
    const float *src = storage_->data();

    walk(shape_, strides_, offset_, broadcast_strides(kept, out.strides_, shape_), 0,
         [&](size_t i, size_t p, size_t q)
         {
             if (arg[q] == SIZE_MAX || src[p] > dst[q]) // ties go to the first max
             {
                 dst[q] = src[p];
                 arg[q] = i;
             }
         });

    Shape shape = kept;
    if (!keepdim)
        shape.erase(shape.begin() + d);

    // The whole grad goes to the element that won.
    return record(out.reshape(shape), {*this}, [in = shape_, kept, arg = std::move(arg)](const Tensor &g)
                  {
                      Tensor gx = zeros(in);
                      Tensor gk = g.reshape(kept); // reshape always returns a contiguous tensor
                      for (size_t q = 0; q < arg.size(); q++)
                          (*gx.storage_)[arg[q]] = (*gk.storage_)[gk.offset_ + q];
                      return vector{gx};
                  });
}

constexpr size_t KERNEL_CHUNK = 1024;

static void exp_kernel(float *dst, const float *src, size_t n)
{
    for (size_t i = 0; i < n; i += KERNEL_CHUNK)
    {
        int len = int(min(KERNEL_CHUNK, n - i));
        vvexpf(dst + i, src + i, &len);
    }
}

// sigmoid(x) = 1 / (1 + exp(-x))
static void sigmoid_kernel(float *dst, const float *src, size_t n)
{
    float neg[KERNEL_CHUNK];

    for (size_t i = 0; i < n; i += KERNEL_CHUNK)
    {
        int len = int(min(KERNEL_CHUNK, n - i));
        for (int j = 0; j < len; j++)
            neg[j] = -src[i + j];
        vvexpf(dst + i, neg, &len);
        for (int j = 0; j < len; j++)
            dst[i + j] = 1.0f / (1.0f + dst[i + j]);
    }
}

// silu(x) = x * sigmoid(x)
static void silu_kernel(float *dst, const float *src, size_t n)
{
    sigmoid_kernel(dst, src, n);
    for (size_t i = 0; i < n; i++)
        dst[i] *= src[i];
}

// silu'(x) = s * (1 + x * (1 - s)), with s = sigmoid(x)
static void silu_grad_kernel(float *dst, const float *src, size_t n)
{
    sigmoid_kernel(dst, src, n);
    for (size_t i = 0; i < n; i++)
        dst[i] *= 1.0f + src[i] * (1.0f - dst[i]);
}

// Runs a kernel over every element of t
static Tensor elementwise(const Tensor &t, void (*kernel)(float *, const float *, size_t))
{
    NoGrad no_grad;
    const Tensor c = t.contiguous();
    Tensor out(c.shape());
    kernel(out.data(), c.data(), c.numel());
    return out;
}

// Elementwise math. Rules that need the output save `y` before record() attaches its node, so the
// closure never points back at its own node (that cycle would leak the whole graph).

Tensor Tensor::exp() const
{
    Tensor y = elementwise(*this, exp_kernel);
    return record(y, {*this}, [y = Saved(y)](const Tensor &g) { return vector{g * y.get()}; });
}

Tensor Tensor::log() const
{
    return record(map([](float x) { return std::log(x); }), {*this},
                  [x = Saved(*this)](const Tensor &g) { return vector{g / x.get()}; });
}

Tensor Tensor::sqrt() const
{
    Tensor y = map([](float x) { return std::sqrt(x); });
    return record(y, {*this}, [y = Saved(y)](const Tensor &g) { return vector{g / (y.get() * 2.0f)}; });
}

Tensor Tensor::pow(float exponent) const
{
    return record(map([exponent](float x) { return std::pow(x, exponent); }), {*this},
                  [x = Saved(*this), exponent](const Tensor &g)
                  { return vector{g * x.get().pow(exponent - 1) * exponent}; });
}

Tensor Tensor::tanh() const
{
    Tensor y = map([](float x) { return std::tanh(x); });
    return record(y, {*this}, [y = Saved(y)](const Tensor &g)
                  { return vector{g * (1.0f - y.get() * y.get())}; });
}

Tensor Tensor::relu() const
{
    Tensor y = map([](float x) { return std::max(x, 0.0f); });
    return record(y, {*this}, [y = Saved(y)](const Tensor &g)
                  { return vector{g * y.get().map([](float a) { return a > 0 ? 1.0f : 0.0f; })}; });
}

Tensor Tensor::silu() const
{
    return record(elementwise(*this, silu_kernel), {*this},
                  [x = Saved(*this)](const Tensor &g) { return vector{g * elementwise(x.get(), silu_grad_kernel)}; });
}

// One graph node with a hand-written backward, instead of the five that composing ops would record.
Tensor Tensor::softmax(int dim) const
{
    size_t d = normalize_dim(dim, ndim());
    if (shape_[d] == 0)
        return clone(); // nothing to normalize

    Tensor y;
    {
        NoGrad no_grad;
        Tensor e = (*this - max(dim, true)).exp(); // subtracting the max keeps exp from overflowing
        y = e / e.sum(dim, true);
    }

    return record(y, {*this}, [y = Saved(y), dim](const Tensor &g)
                  {
                      const Tensor &s = y.get();
                      return vector{s * (g - (g * s).sum(dim, true))};
                  });
}

// One pass that maps (a, b) -> (a cos - b sin, b cos + a sin)
Tensor Tensor::rope(const Tensor &cos, const Tensor &sin) const
{
    if (!defined() || !cos.defined() || !sin.defined())
        throw logic_error("Undefined tensor");
    if (ndim() < 2)
        throw invalid_argument("rope needs at least 2 dimensions");

    size_t n = shape_.end()[-2], d = shape_.back();
    if (d % 2 != 0 || cos.shape_ != Shape{n, d} || sin.shape_ != Shape{n, d})
        throw invalid_argument("rope needs an even last dim and {n, d} cos and sin tables");

    const Tensor c = cos.contiguous(), s = sin.contiguous();
    const float *ct = c.storage_->data() + c.offset_;
    const float *st = s.storage_->data() + s.offset_;

    Tensor out(shape_);
    float *dst = out.storage_->data();
    const float *src = storage_->data();
    const size_t step = strides_.back();

    Shape rows(shape_.begin(), shape_.end() - 1);
    walk(rows, Shape(strides_.begin(), strides_.end() - 1), offset_, contiguous_strides(rows), 0,
         [&](size_t r, size_t p, size_t)
         {
             const float *x = src + p, *cr = ct + (r % n) * d, *sr = st + (r % n) * d;
             float *y = dst + r * d;
             for (size_t i = 0; i < d; i += 2)
             {
                 float a = x[i * step], b = x[(i + 1) * step];
                 y[i] = a * cr[i] - b * sr[i];
                 y[i + 1] = b * cr[i + 1] + a * sr[i + 1];
             }
         });

    return record(out, {*this}, [c, s](const Tensor &g) { return vector{g.rope(c, -s)}; });
}

// Autograd

// Per thread, like PyTorch: a new thread starts with grad mode on.
static thread_local bool grad_enabled = true;

NoGrad::NoGrad() : prev_(grad_enabled) { grad_enabled = false; }
NoGrad::~NoGrad() { grad_enabled = prev_; }

Tensor Tensor::record(Tensor out, vector<Tensor> inputs, function<vector<Tensor>(const Tensor &)> backward)
{
    out.node_ = nullptr; // views start as a copy of their input and must not inherit its node

    if (grad_enabled && any_of(inputs.begin(), inputs.end(), [](const Tensor &t) { return t.node_ != nullptr; }))
        out.node_ = make_shared<Node>(Node{Tensor(), std::move(inputs), std::move(backward)});

    return out;
}

// Undoes broadcasting: sums g over the leading dims and the dims that were 1 in `shape`.
static Tensor sum_to(Tensor g, const Shape &shape)
{
    while (g.ndim() > shape.size())
        g = g.sum(0);

    for (size_t i = 0; i < shape.size(); i++)
        if (shape[i] == 1 && g.shape()[i] != 1)
            g = g.sum(int(i), true);

    return g;
}

// A tensor used twice gets the sum of both grads. Leaf grads get their own contiguous storage
// so an optimizer can update them in place without touching another tensor's grad.
static void add_grad(Node &n, const Tensor &g)
{
    if (n.grad.defined())
        n.grad = n.grad + g;
    else
        n.grad = n.backward ? g : g.clone();
}

Tensor &Tensor::requires_grad()
{
    if (!defined())
        throw logic_error("Undefined tensor");

    if (!node_ || node_->backward) // an existing leaf keeps its node, which its copies share
        node_ = make_shared<Node>();

    return *this;
}

Tensor Tensor::grad() const
{
    return node_ ? node_->grad : Tensor();
}

void Tensor::zero_grad()
{
    if (node_)
        node_->grad = Tensor();
}

Tensor Tensor::detach() const
{
    Tensor out = *this;
    out.node_ = nullptr;
    return out;
}

void Tensor::backward()
{
    if (!node_)
        throw logic_error("backward() on a tensor that does not require grad");

    // Topological order: every node comes after all of its inputs.
    vector<Node *> order;
    unordered_set<Node *> seen;
    function<void(Node *)> visit = [&](Node *n)
    {
        if (!seen.insert(n).second)
            return;
        for (const Tensor &in : n->inputs)
            if (in.node_)
                visit(in.node_.get());
        order.push_back(n);
    };
    visit(node_.get());

    NoGrad no_grad; // grad math must not build a graph of its own
    add_grad(*node_, ones(shape_));

    for (auto it = order.rbegin(); it != order.rend(); ++it)
    {
        Node &n = **it;
        if (!n.backward)
            continue;

        vector<Tensor> grads = n.backward(n.grad);
        n.grad = Tensor(); // non-leaf grads are consumed once; dropping them frees activation-sized memory

        for (size_t i = 0; i < grads.size(); i++)
            if (n.inputs[i].node_)
                add_grad(*n.inputs[i].node_, sum_to(grads[i], n.inputs[i].shape_));
    }
}
