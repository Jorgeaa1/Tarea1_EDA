#ifndef _UTILS_HPP
#define _UTILS_HPP
#include <vector>
#include <cstddef>
#include <cmath>

float vec_compute_distance(const float* a, const float* b, size_t dim); 
void vec_add(float* acc, const float* x, size_t dim);
void vec_divide(float* a, size_t denom, size_t dim);
void set_array(float* a, size_t dim, float value);
float vec_compute_avg_dif(const float* a, const float* b, size_t n);
void print_array(const float* a, size_t dim);

// argsort
std::vector<size_t> argsort(const std::vector<float>& v);

#endif