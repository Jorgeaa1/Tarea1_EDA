#include "utils.hpp"
#include "matrix.hpp"
#include "cluster.hpp"
#include "simsearch.hpp"
#include <iostream>
#include <vector>
#include <chrono>
#include <cstdlib> // para el srand

static void print_idx(const std::vector<size_t>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        std::cout << v[i] << (i + 1 < v.size() ? ' ' : '\n');
    }
}

static std::vector<float> dists_topm(const Matrix& X, const float* q,
                                     const std::vector<size_t>& idxs, size_t m){
    std::vector<float> ds;
    ds.reserve(m);
    const size_t dim = X.getDim();
    for (size_t i = 0; i < m && i < idxs.size(); ++i) {
        const float* xi = X.getRow(idxs[i]);
        ds.push_back(vec_compute_distance(q, xi, dim));
    }
    return ds;
}

static void print_dists_for(const Matrix& X, const float* q, const std::vector<size_t>& idxs) {
    const size_t dim = X.getDim();
    for (size_t i = 0; i < idxs.size(); ++i) {
        const float* xi = X.getRow(idxs[i]);
        float d = vec_compute_distance(q, xi, dim);
        std::cout << "(" << idxs[i] << ": " << d << ") ";
    }
    std::cout << "\n";
}
template<typename T>
static double avg(const std::vector<T>& v){
    if (v.empty()) return 0.0;
    double s = 0.0; for (auto x : v) s += double(x);
    return s / double(v.size());
}
static std::vector<float> topm_dists(const Matrix& X, const float* q,
                                     const std::vector<size_t>& idxs, size_t m) {
    std::vector<float> ds; ds.reserve(m);
    const size_t dim = X.getDim();
    for (size_t i = 0; i < m && i < idxs.size(); ++i) {
        const float* xi = X.getRow(idxs[i]);
        ds.push_back(vec_compute_distance(q, xi, dim));
    }
    return ds;
}
static double avg_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t m = a.size() < b.size() ? a.size() : b.size();
    if (m == 0) return 0.0;
    double s = 0.0; for (size_t i = 0; i < m; ++i) s += std::abs(double(a[i]) - double(b[i]));
    return s / double(m);
}

int main() {
    Matrix X("/home/eda/clustering/data_eda.npy");
    Matrix Q("/home/eda/clustering/queries_eda.npy");

    const size_t n = X.getN();
    const size_t dim = X.getDim();
    //para elegir m
    int a;
    std::cout << "Por favor, ingresa un número para 'm' (la cantidad de indices mas cercanos): "; 
    std::cin >> a;
    const size_t m = a;


    const float* q0 = Q.getRow(0);


    std::vector<float> dist_all(n);
    auto tA0 = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < n; ++i) dist_all[i] = vec_compute_distance(q0, X.getRow(i), dim);
    auto tA1 = std::chrono::high_resolution_clock::now();
    std::vector<size_t> ord_all = argsort(dist_all);
    auto tA2 = std::chrono::high_resolution_clock::now();

    size_t cmp_exh = n;
    double time_exh_no_sort_ms   = std::chrono::duration<double, std::milli>(tA1 - tA0).count();
    double time_exh_with_sort_ms = std::chrono::duration<double, std::milli>(tA2 - tA0).count();
    std::vector<size_t> top_exh(ord_all.begin(), ord_all.begin() + m);

    std::cout << "\n=== RESULTADOS BUSQUEDA EXHAUSTIVA ===\n";
    std::cout << "Comparaciones: " << cmp_exh << "\n";
    std::cout << "Tiempo: " << time_exh_with_sort_ms << " ms\n";
    std::cout << "Top indices: "; print_idx(top_exh);

    srand(0);
    size_t k_demo = 8;
    Cluster cl_demo(X, k_demo);
    cl_demo.applyClustering();

    // 1) distancias a centroides (una vez)
    std::vector<float> dc(k_demo);
    auto tB0 = std::chrono::high_resolution_clock::now();
    for (size_t j = 0; j < k_demo; ++j)
        dc[j] = vec_compute_distance(q0, cl_demo.getCentroid(j), dim);

    std::vector<size_t> ordc = argsort(dc);

    // 2) recolectar puntos hasta ≥ m y calcular sus distancias (una vez)
    std::vector<size_t> cand; cand.reserve(m * 2);
    std::vector<float>  dist_cand; dist_cand.reserve(m * 2);
    size_t cmp_centroids = k_demo;
    size_t cmp_points = 0;

    for (size_t cid : ordc) {
        std::vector<size_t> inds = cl_demo.getInds(cid);
        for (size_t idx : inds) {
            dist_cand.push_back(vec_compute_distance(q0, X.getRow(idx), dim));
            cand.push_back(idx);
            ++cmp_points;
        }
        if (cand.size() >= m) break;
    }
    auto tB1 = std::chrono::high_resolution_clock::now(); 

    std::vector<size_t> ord_cand = argsort(dist_cand);
    std::vector<size_t> top_clu; top_clu.reserve(m);
    for (size_t i = 0; i < m && i < ord_cand.size(); ++i) top_clu.push_back(cand[ord_cand[i]]);
    auto tB2 = std::chrono::high_resolution_clock::now();

    double time_clu_no_sort_ms   = std::chrono::duration<double, std::milli>(tB1 - tB0).count();
    double time_clu_with_sort_ms = std::chrono::duration<double, std::milli>(tB2 - tB0).count();

    std::cout << "\n=== RESULTADOS BUSQUEDA CON CLUSTERS ===\n";
    std::cout << "Comparaciones: " << (cmp_centroids + cmp_points) << " (cluster "
              << (ordc.empty()? 0 : ordc[0]) << ")\n";
    std::cout << "Tiempo: " << time_clu_with_sort_ms << " ms\n";
    std::cout << "Top indices: "; print_idx(top_clu);

    // comparaciones utiles, se usaron 2 veces
    auto d_exh = topm_dists(X, q0, top_exh, m);
    auto d_clu = topm_dists(X, q0, top_clu, m);

    // tabla2: m fijo (valor designado por usuario), k variable 
    std::vector<size_t> Ks = {0, 8, 16, 32, 64, 128};
    std::cout << "\n======= TABLA PARA DIFERENTES NUMEROS DE CLUSTERS =======\n";
    std::cout << "m,k-clusters,comparaciones,tiempo_exahuastiva,tiempo_clusters,error\n";

    for (size_t k : Ks) {
        // semilla fija, para los clusters
        srand(0);
        Cluster cl(X, k > 0 ? k : 1);
        if (k > 0) cl.applyClustering();

        double sum_exh_t = 0.0, sum_clu_t = 0.0, sum_err = 0.0;
        double sum_cmp   = 0.0;

        for (size_t qi = 0; qi < Q.getN(); ++qi) {
            const float* q = Q.getRow(qi);

            //  (una vez distancias, luego ordenar)
            auto t0 = std::chrono::high_resolution_clock::now();
            std::vector<float> d_all(n);
            for (size_t i = 0; i < n; ++i) d_all[i] = vec_compute_distance(q, X.getRow(i), dim);
            auto t1 = std::chrono::high_resolution_clock::now();
            std::vector<size_t> oa = argsort(d_all);
            auto t2 = std::chrono::high_resolution_clock::now();
            std::vector<size_t> base(oa.begin(), oa.begin() + m);
            double t_exh = std::chrono::duration<double, std::milli>(t2 - t0).count();

            // Clusters
            double t_clu = t_exh;
            std::vector<size_t> res = base;
            size_t cmpc = 0, cmpp = 0;

            if (k > 0) {
                auto c0 = std::chrono::high_resolution_clock::now();

                std::vector<float> dcent(k);
                for (size_t j = 0; j < k; ++j) dcent[j] = vec_compute_distance(q, cl.getCentroid(j), dim);
                std::vector<size_t> oc = argsort(dcent);
                cmpc = k;

                std::vector<size_t> cand;
                std::vector<float>  dcand;
                for (size_t cid : oc) {
                    std::vector<size_t> inds = cl.getInds(cid);
                    for (size_t idx : inds) {
                        dcand.push_back(vec_compute_distance(q, X.getRow(idx), dim));
                        cand.push_back(idx);
                        ++cmpp;
                    }
                    if (cand.size() >= m) break;
                }
                std::vector<size_t> ocand = argsort(dcand);
                res.clear();
                for (size_t i = 0; i < m && i < ocand.size(); ++i) res.push_back(cand[ocand[i]]);

                auto c1 = std::chrono::high_resolution_clock::now();
                t_clu = std::chrono::duration<double, std::milli>(c1 - c0).count();
            }

            auto da = topm_dists(X, q, base, m);
            auto db = topm_dists(X, q, res,  m);
            sum_err += avg_abs_diff(da, db);

            sum_exh_t += t_exh;
            sum_clu_t += t_clu;
            sum_cmp   += (k == 0 ? double(n) : double(cmpc + cmpp));
        }

        double avg_exh = sum_exh_t / double(Q.getN());
        double avg_clu = sum_clu_t / double(Q.getN());
        double avg_cmp = sum_cmp   / double(Q.getN());
        double avg_err = sum_err   / double(Q.getN());


        std::cout << m << "," << k << "," << avg_cmp << "," << avg_exh << "," << avg_clu << "," << avg_err <<"\n";
    }

     // tabla2: k fijo (8), m variable 
    std::vector<size_t> Ms = {16, 32, 64, 128};
    const size_t k_fixed = 8;

    std::cout << "\n======= TABLA PARA K=8 Y M VARIABLES =======\n";
    std::cout << "m,k-clusters,comparaciones,tiempo_exhaustiva,tiempo_clusters,error\n";

    for (size_t m_var : Ms) {
        srand(0);
        Cluster C3(X, k_fixed);
        C3.applyClustering();

        double sum_exh_t=0.0, sum_clu_t=0.0, sum_err=0.0, sum_cmp=0.0;

        for (size_t qi=0; qi<Q.getN(); ++qi) {
            const float* q = Q.getRow(qi);

            // exhaustiva
            auto e0 = std::chrono::high_resolution_clock::now();
            std::vector<float> dal(n);
            for (size_t i=0;i<n;++i) dal[i]=vec_compute_distance(q, X.getRow(i), dim);
            std::vector<size_t> oa = argsort(dal);
            std::vector<size_t> base(oa.begin(), oa.begin()+m_var);
            auto e1 = std::chrono::high_resolution_clock::now();
            double t_exh = std::chrono::duration<double, std::milli>(e1 - e0).count();

            // clusters
            auto cc0 = std::chrono::high_resolution_clock::now();
            std::vector<float> dcent(k_fixed);
            for (size_t j=0;j<k_fixed;++j) dcent[j]=vec_compute_distance(q, C3.getCentroid(j), dim);
            std::vector<size_t> oc = argsort(dcent);

            size_t cmpc = k_fixed, cmpp = 0;
            std::vector<size_t> cand2;
            std::vector<float>  dc2;
            for (size_t cid: oc){
                std::vector<size_t> inds2 = C3.getInds(cid);
                for (size_t idx: inds2){
                    dc2.push_back(vec_compute_distance(q, X.getRow(idx), dim));
                    cand2.push_back(idx);
                    ++cmpp;
                }
                if (cand2.size() >= m_var) break;
            }
            std::vector<size_t> oc2 = argsort(dc2);
            std::vector<size_t> res;
            for (size_t i=0;i<m_var && i<oc2.size();++i) res.push_back(cand2[oc2[i]]);
            auto cc1 = std::chrono::high_resolution_clock::now();
            double t_clu = std::chrono::duration<double, std::milli>(cc1 - cc0).count();

            // acumular
            auto da = dists_topm(X, q, base, m_var);
            auto db = dists_topm(X, q, res , m_var);
            sum_err += avg_abs_diff(da, db);
            sum_exh_t += t_exh;
            sum_clu_t += t_clu;
            sum_cmp   += double(cmpc + cmpp);
        }

        std::cout << m_var << "," << k_fixed << ","
                  << (sum_cmp / double(Q.getN())) << ","
                  << (sum_exh_t / double(Q.getN())) << ","
                  << (sum_clu_t / double(Q.getN())) << ","
                  << (sum_err   / double(Q.getN()))  << "\n";
    }

    return 0;
}
