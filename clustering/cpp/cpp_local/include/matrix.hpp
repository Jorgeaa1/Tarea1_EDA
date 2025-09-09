#ifndef _MATRIX_HPP
#define _MATRIX_HPP
#include <string>
#include <cstddef>

class Matrix {
    private:
        float* data;
        size_t n;
        size_t dim;
    public:
        Matrix(size_t _n, size_t _dim);
        explicit Matrix(const std::string &str_file);
        void setAllRandom();
        const float* getRow(size_t row) const;
        void setRow(size_t row, float* vector);
        size_t getN()   const;
        size_t getDim() const;
        const float* getData(); // acceso crudo (usado en Cluster)
        void show() const;
        virtual ~Matrix();

};
#endif
