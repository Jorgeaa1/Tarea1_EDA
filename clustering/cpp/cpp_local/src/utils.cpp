#include "utils.hpp"
#include <iostream>
#include <cmath>

void set_array(float* a, size_t dim, float value){
    for (size_t i = 0; i < dim; ++i) a[i] = value;
}

void vec_add(float* acc, const float* x, size_t dim){
    for (size_t i = 0; i < dim; ++i) acc[i] += x[i];
}

void vec_divide(float* a, size_t denom, size_t dim){
    if (denom == 0) return;
    float d = static_cast<float>(denom);
    for (size_t i = 0; i < dim; ++i) a[i] /= d;
}

float vec_compute_distance(const float* a, const float* b, size_t dim){
    // distancia euclidiana
    double s = 0.0;
    for (size_t i = 0; i < dim; ++i){
        double diff = double(a[i]) - double(b[i]);
        s += diff * diff;
    }
    return static_cast<float>(std::sqrt(s));
}

float vec_compute_avg_dif(const float* a, const float* b, size_t n){
    // Promedio de |a[i] - b[i]|
    if (n == 0) return 0.0f;
    double s = 0.0;
    for (size_t i = 0; i < n; ++i){
        s += std::fabs(double(a[i]) - double(b[i]));
    }
    return static_cast<float>(s / double(n));
}

void print_array(const float* a, size_t dim){
    std::cout << "[";
    for (size_t i = 0; i < dim; ++i){
        std::cout << a[i];
        if (i + 1 < dim) std::cout << ", ";
    }
    std::cout << "]\n";
}

std::vector<size_t> argsort(const std::vector<float>& v){
    // Implementación simple y clara: insertion sort sobre índices
    const size_t n = v.size();
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = i;

    for (size_t i = 1; i < n; ++i){
        size_t key_idx = idx[i];
        float  key_val = v[key_idx];

        size_t j = i;
        while (j > 0){
            size_t prev_idx = idx[j - 1];
            float  prev_val = v[prev_idx];

            // ¿ya está en orden? (menor valor o empate con índice menor)
            if ((prev_val < key_val) || (prev_val == key_val && prev_idx < key_idx)){
                break;
            }
            idx[j] = prev_idx; // desplaza a la derecha
            --j;
        }
        idx[j] = key_idx;
    }
    return idx;
}
