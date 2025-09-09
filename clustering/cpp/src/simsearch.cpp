#include "simsearch.hpp"
#include "utils.hpp"
#include <vector>

// Constructor: recibe los datos, los centroides y el objeto Cluster
SimSearch::SimSearch(const Matrix &data, const Cluster &cluster)
    : mat_data(data), cluster_ref(cluster) {}

// ---------------------------------------------------------------
// Búsqueda secuencial SIN clustering
// ---------------------------------------------------------------
std::vector<size_t> SimSearch::search_without(const float *query, size_t top_k) {
    const size_t n   = mat_data.getN();
    const size_t dim = mat_data.getDim();

    std::vector<float> dist(n);

    // calcular distancias entre query y todos los vectores de X
    for (size_t i = 0; i < n; ++i) {
        const float* xi = mat_data.getRow(i);
        dist[i] = vec_compute_distance(query, xi, dim);
    }

    // ordenar por distancia
    std::vector<size_t> orden = argsort(dist);

    // devolver los top_k más cercanos
    if (top_k > orden.size()) top_k = orden.size();
    return std::vector<size_t>(orden.begin(), orden.begin() + top_k);
}

std::vector<size_t> SimSearch::search_without(const float *query, size_t top_k, size_t &cmp_points) {
    const size_t n   = mat_data.getN();
    const size_t dim = mat_data.getDim();

    std::vector<float> dist(n);
    cmp_points = 0;
    for (size_t i = 0; i < n; ++i) {
        const float* xi = mat_data.getRow(i);
        dist[i] = vec_compute_distance(query, xi, dim);
        ++cmp_points; // 1 comparación por cada punto evaluado
    }
    std::vector<size_t> orden = argsort(dist);
    if (top_k > orden.size()) top_k = orden.size();
    return std::vector<size_t>(orden.begin(), orden.begin() + top_k);
}

// ---------------------------------------------------------------
// Búsqueda CON clustering
// ---------------------------------------------------------------
std::vector<size_t> SimSearch::search_with_clusters(const float *query, size_t top_k) {
    const size_t dim = mat_data.getDim();
    const size_t k   = cluster_ref.getK();
    if (k == 0) return search_without(query, top_k);

    // 1) distancias a centroides
    std::vector<float> dc(k);
    for (size_t j = 0; j < k; ++j) {
        const float* c = cluster_ref.getCentroid(j);
        dc[j] = vec_compute_distance(query, c, dim);
    }

    // 2) orden de clusters por cercanía
    std::vector<size_t> ordc = argsort(dc);

    // 3) recolectar candidatos hasta cubrir top_k
    std::vector<size_t> cand;
    std::vector<float>  dist;
    for (size_t cid : ordc) {
        std::vector<size_t> inds = cluster_ref.getInds(cid);
        for (size_t idx : inds) {
            const float* xi = mat_data.getRow(idx);
            float d = vec_compute_distance(query, xi, dim);
            cand.push_back(idx);
            dist.push_back(d);
        }
        if (cand.size() >= top_k) break;
    }
    if (cand.empty()) return {};

    // 4) ordenar solo candidatos
    std::vector<size_t> ordcand = argsort(dist);
    if (top_k > ordcand.size()) top_k = ordcand.size();

    std::vector<size_t> out;
    out.reserve(top_k);
    for (size_t i = 0; i < top_k; ++i) out.push_back(cand[ordcand[i]]);
    return out;
}

std::vector<size_t> SimSearch::search_with_clusters(const float *query, size_t top_k,
                                                    size_t &cmp_centroids, size_t &cmp_points) {
    const size_t dim = mat_data.getDim();
    const size_t k   = cluster_ref.getK();
    if (k == 0) {
        cmp_centroids = 0;
        return search_without(query, top_k, cmp_points);
    }

    // 1) distancias a centroides
    std::vector<float> dc(k);
    cmp_centroids = 0;
    for (size_t j = 0; j < k; ++j) {
        const float* c = cluster_ref.getCentroid(j);
        dc[j] = vec_compute_distance(query, c, dim);
        ++cmp_centroids; // 1 por cada centroide
    }

    // 2) orden de clusters por cercanía
    std::vector<size_t> ordc = argsort(dc);

    // 3) recolectar candidatos
    std::vector<size_t> cand;
    std::vector<float>  dist;
    cmp_points = 0;
    for (size_t cid : ordc) {
        std::vector<size_t> inds = cluster_ref.getInds(cid);
        for (size_t idx : inds) {
            const float* xi = mat_data.getRow(idx);
            float d = vec_compute_distance(query, xi, dim);
            cand.push_back(idx);
            dist.push_back(d);
            ++cmp_points; // 1 por cada punto candidato evaluado
        }
        if (cand.size() >= top_k) break;
    }
    if (cand.empty()) return {};

    // 4) ordenar candidatos
    std::vector<size_t> ordcand = argsort(dist);
    if (top_k > ordcand.size()) top_k = ordcand.size();

    std::vector<size_t> out;
    out.reserve(top_k);
    for (size_t i = 0; i < top_k; ++i) out.push_back(cand[ordcand[i]]);
    return out;
}
