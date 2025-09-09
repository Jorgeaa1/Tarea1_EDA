#ifndef _SIM_SEARCH_HPP
#define _SIM_SEARCH_HPP
#include "matrix.hpp"
#include "cluster.hpp"
#include <vector>


class SimSearch {
    private:
    const Matrix  &mat_data;     // data a procesar 
    const Cluster &cluster_ref;  //centroidess

    public:
    SimSearch(const Matrix &data, const Cluster &cluster); //se modificó las entradas pq daban error
    // busqueda sin clusters
    std::vector<size_t> search_without(const float *query, size_t top_k);

    // busqueda con clustering
    std::vector<size_t> search_with_clusters(const float *query, size_t top_k);

    // versiones con contadores de comparaciones (para la experimentacion)
    std::vector<size_t> search_without(const float *query, size_t top_k, size_t &cmp_points);

    std::vector<size_t> search_with_clusters(const float *query, size_t top_k, size_t &cmp_centroids, size_t &cmp_points);

};
#endif