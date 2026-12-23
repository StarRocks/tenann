#include "data.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

#include "faiss/utils/distances.h"

namespace bench {

std::vector<float> MakeRows(const std::string& kind, int64_t n, int dim, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  const size_t d = dim;
  std::vector<float> v(size_t(n) * d);
  // clustered / dups: 8 gaussian centers; tight: 1000 centers in [-1, 1], members 0.001 away
  const bool tight = kind == "tight";
  std::vector<float> centers((tight ? 1000 : 8) * d);
  for (auto& x : centers) x = tight ? u(rng) : g(rng) * 3.0f;
  std::uniform_int_distribution<int> pick(0, 999);
  std::vector<float> scale(d, 1.0f);
  if (kind == "skewed")  // per-dimension scales from 1e-3 to 1e3
    for (size_t j = 0; j < d; j++) scale[j] = std::pow(10.0f, -3.0f + 6.0f * float(j % 13) / 12.0f);
  if (kind == "dominant") scale[0] = 100.0f;  // one dimension 100x the others
  for (int64_t i = 0; i < n; i++) {
    const float* c = tight ? centers.data() + size_t(pick(rng)) * d : nullptr;
    for (size_t j = 0; j < d; j++) {
      float x = g(rng);
      if (kind == "clustered") x = centers[(i % 8) * d + j] + 0.2f * x;
      else if (kind == "constant") x = 0.5f;
      else if (kind == "dups") x = centers[(i % 3) * d + j];
      else if (kind == "huge") x *= 1e30f;
      else if (kind == "tiny") x *= 1e-30f;
      else if (kind == "zerorows" && i % 10 == 3) x = 0.0f;
      else if (tight) x = c[j] + 0.001f * x;
      else x *= scale[j];
      v[size_t(i) * d + j] = x;
    }
  }
  if (n > 0 && kind == "inf") v[size_t(n / 2) * d + d / 2] = INFINITY;
  if (n > 0 && kind == "nan") v[size_t(n / 2) * d] = NAN;
  return v;
}

std::vector<uint8_t> MakeNulls(int64_t n, bool with_nulls) {
  std::vector<uint8_t> nulls(n, 0);
  if (with_nulls)
    for (int64_t i = 0; i < n; i += 5) nulls[i] = 1;
  return nulls;
}

std::vector<float> ReadF32(const std::string& path, int64_t rows, int dim, int64_t first_row) {
  std::vector<float> x(size_t(rows) * dim);
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  const size_t want = x.size() * sizeof(float);
  const off_t base = off_t(first_row) * dim * sizeof(float);
  size_t got = 0;
  while (got < want) {
    ssize_t r = pread(fd, reinterpret_cast<char*>(x.data()) + got, want - got, base + got);
    if (r <= 0) {
      close(fd);
      throw std::runtime_error("short read " + path);
    }
    got += r;
  }
  close(fd);
  return x;
}

void WriteF32(const std::string& path, const std::vector<float>& x) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f || fwrite(x.data(), sizeof(float), x.size(), f) != x.size())
    throw std::runtime_error("cannot write " + path);
  fclose(f);
}

void NormalizeRows(float* x, int64_t n, int dim) {
#pragma omp parallel for
  for (int64_t i = 0; i < n; i++) {
    float* r = x + size_t(i) * dim;
    double s = 0;
    for (int j = 0; j < dim; j++) s += double(r[j]) * r[j];
    if (s > 0 && std::isfinite(s)) {
      const double inv = 1.0 / std::sqrt(s);
      for (int j = 0; j < dim; j++) r[j] = float(r[j] * inv);
    }
  }
}

bool RowFinite(const float* x, int dim) {
  for (int j = 0; j < dim; j++)
    if (!std::isfinite(x[j])) return false;
  return true;
}

double ExactScore(const std::string& metric, const float* q, const float* x, int dim) {
  double dot = 0, qq = 0, xx = 0, l2 = 0;
  for (int j = 0; j < dim; j++) {
    dot += double(q[j]) * x[j];
    qq += double(q[j]) * q[j];
    xx += double(x[j]) * x[j];
    l2 += (double(q[j]) - x[j]) * (double(q[j]) - x[j]);
  }
  if (metric == "l2") return l2;
  if (metric == "ip") return dot;
  if (qq == 0 || xx == 0) return 0;
  return dot / std::sqrt(qq * xx);
}

std::vector<int64_t> BruteForceTopK(const std::string& metric, const float* rows, int64_t n,
                                    const float* queries, int64_t nq, int dim, int k) {
  std::vector<int64_t> labels(size_t(nq) * k, -1);
  std::vector<float> dist(size_t(nq) * k);
  if (metric == "l2") {
    faiss::knn_L2sqr(queries, rows, dim, nq, n, k, dist.data(), labels.data());
    return labels;
  }
  std::vector<float> nr, nq_;
  const float* r = rows;
  const float* q = queries;
  if (metric == "cos") {
    nr.assign(rows, rows + size_t(n) * dim);
    nq_.assign(queries, queries + size_t(nq) * dim);
    NormalizeRows(nr.data(), n, dim);
    NormalizeRows(nq_.data(), nq, dim);
    r = nr.data();
    q = nq_.data();
  }
  faiss::knn_inner_product(q, r, dim, nq, n, k, dist.data(), labels.data());
  return labels;
}

}  // namespace bench
