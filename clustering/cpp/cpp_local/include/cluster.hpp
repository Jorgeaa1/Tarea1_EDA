#ifndef _CLUSTER_HPP
#define _CLUSTER_HPP
#include "matrix.hpp"
#include <vector>
#include <cstddef>

class Cluster {
    private:
        const Matrix &mat_data;   // datos X
        Matrix mat_centroids;     // centroides (k x dim)
        size_t k_clusters;        // k
        std::vector<size_t>* inds; // arreglo de vectores de índices por cluster

    public:
        Cluster(const Matrix &mat, size_t k);
        void compute_clusters();
        void update_centroids();
        void applyClustering();
        const float* getCentroid(size_t i) const;
        std::vector<size_t> getInds(size_t i) const;
        void print_clusters() const;
        size_t getK() const { 
            return k_clusters; 
        }

    // (opcional) acceso de solo lectura a la matriz de centroides
    const Matrix& getCentroids() const { 
        return mat_centroids;
    }

    ~Cluster();
};
#endif