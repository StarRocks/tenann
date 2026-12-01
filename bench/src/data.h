// Rows to index: synthetic distributions for the matrix and the hard recall sets, f32 files for
// real data, exact scores and brute-force ground truth.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bench {

// Synthetic kinds. The first nine are the matrix edge cases. skewed spreads per-dimension scales
// from 1e-3 to 1e3; dominant (one dimension 100x) and tight (1000 clusters, members 0.001 from the
// center) are where 8-bit build distances measured the largest recall loss.
//   gauss clustered constant dups huge tiny inf nan zerorows | skewed dominant tight
std::vector<float> MakeRows(const std::string& kind, int64_t n, int dim, uint32_t seed);

// Null flags for a case with ids-null: every 5th row is null.
std::vector<uint8_t> MakeNulls(int64_t n, bool with_nulls);

std::vector<float> ReadF32(const std::string& path, int64_t rows, int dim, int64_t first_row = 0);
void WriteF32(const std::string& path, const std::vector<float>& x);

// Scales each finite, non-zero row to unit length in place.
void NormalizeRows(float* x, int64_t n, int dim);

bool RowFinite(const float* x, int dim);

// The logical score tenann returns: squared L2 for l2, dot product for ip, cosine for cos.
double ExactScore(const std::string& metric, const float* q, const float* x, int dim);
inline bool Better(bool lower_is_better, double a, double b) { return lower_is_better ? a < b : a > b; }

// Exact top-k row numbers of every query over all rows (cos normalizes both sides first).
// Result: nq * k row numbers, -1 padded.
std::vector<int64_t> BruteForceTopK(const std::string& metric, const float* rows, int64_t n,
                                    const float* queries, int64_t nq, int dim, int k);

}  // namespace bench
