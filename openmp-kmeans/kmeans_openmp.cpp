#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <vector>

// 定义图像尺寸和聚类中心数量
const int WIDTH = 500;
const int HEIGHT = 500;
const int K = 4;
const int MAX_ITER = 100;

// 定义像素结构
struct Pixel {
    int x, y;
    double value;
    int cluster;
};

// 计算两个像素点的欧氏距离
double euclidean_distance(const Pixel& a, const Pixel& b) {
    return sqrt(pow(a.x - b.x, 2) + pow(a.y - b.y, 2) + pow(a.value - b.value, 2));
}

// 串行K-Means聚类算法
void kmeans_serial(std::vector<Pixel>& data, std::vector<Pixel>& centroids) {
    int n = data.size();
    bool converged = false;

    for (int iter = 0; iter < MAX_ITER && !converged; ++iter) {
        converged = true;

        // 更新每个点的标签
        for (int i = 0; i < n; ++i) {
            double min_dist = euclidean_distance(data[i], centroids[0]);
            int label = 0;
            for (int j = 1; j < K; ++j) {
                double dist = euclidean_distance(data[i], centroids[j]);
                if (dist < min_dist) {
                    min_dist = dist;
                    label = j;
                }
            }
            if (data[i].cluster != label) {
                data[i].cluster = label;
                converged = false;
            }
        }

        // 计算新的聚类中心
        std::vector<Pixel> new_centroids(K, {0, 0, 0, 0});
        std::vector<int> counts(K, 0);

        for (int i = 0; i < n; ++i) {
            int label = data[i].cluster;
            new_centroids[label].x += data[i].x;
            new_centroids[label].y += data[i].y;
            new_centroids[label].value += data[i].value;
            counts[label]++;
        }

        for (int j = 0; j < K; ++j) {
            if (counts[j] > 0) {
                new_centroids[j].x /= counts[j];
                new_centroids[j].y /= counts[j];
                new_centroids[j].value /= counts[j];
            }
        }

        centroids = new_centroids;
    }
}

// 并行K-Means聚类算法
void kmeans_parallel(std::vector<Pixel>& data, std::vector<Pixel>& centroids) {
    int n = data.size();
    bool converged = false;

    for (int iter = 0; iter < MAX_ITER && !converged; ++iter) {
        converged = true;

// 更新每个点的标签
#pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            double min_dist = euclidean_distance(data[i], centroids[0]);
            int label = 0;
            for (int j = 1; j < K; ++j) {
                double dist = euclidean_distance(data[i], centroids[j]);
                if (dist < min_dist) {
                    min_dist = dist;
                    label = j;
                }
            }
            if (data[i].cluster != label) {
                data[i].cluster = label;
                converged = false;
            }
        }

        // 计算新的聚类中心
        std::vector<Pixel> new_centroids(K, {0, 0, 0, 0});
        std::vector<int> counts(K, 0);

#pragma omp parallel for reduction(+ : new_centroids[ : K], counts[ : K])
        for (int i = 0; i < n; ++i) {
            int label = data[i].cluster;
            new_centroids[label].x += data[i].x;
            new_centroids[label].y += data[i].y;
            new_centroids[label].value += data[i].value;
            counts[label]++;
        }

        for (int j = 0; j < K; ++j) {
            if (counts[j] > 0) {
                new_centroids[j].x /= counts[j];
                new_centroids[j].y /= counts[j];
                new_centroids[j].value /= counts[j];
            }
        }

        centroids = new_centroids;
    }
}

void save_result(const std::vector<Pixel>& data, const std::string& filename) {
    std::ofstream outfile(filename);
    for (const auto& pixel : data) {
        outfile << pixel.x << " " << pixel.y << " " << pixel.value << " " << pixel.cluster
                << std::endl;
    }
    outfile.close();
}

int main() {
    // 生成随机图像数据
    std::vector<Pixel> data(WIDTH * HEIGHT);
    for (int i = 0; i < WIDTH; ++i) {
        for (int j = 0; j < HEIGHT; ++j) {
            data[i * HEIGHT + j] = {i, j, static_cast<double>(rand() % 256), 0};
        }
    }

    // 初始化聚类中心
    std::vector<Pixel> centroids(K);
    for (int i = 0; i < K; ++i) {
        centroids[i] = data[rand() % data.size()];
    }

    // 执行串行K-Means聚类
    std::vector<Pixel> serial_data = data;
    std::vector<Pixel> serial_centroids = centroids;
    kmeans_serial(serial_data, serial_centroids);
    save_result(serial_data, "kmeans_result_serial.txt");

    // 执行并行K-Means聚类
    kmeans_parallel(data, centroids);
    save_result(data, "kmeans_result_parallel.txt");

    return 0;
}
