#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <mpi.h>
#include <omp.h>
#include <opencv2/opencv.hpp>
#include <vector>

// 定义图像尺寸和聚类中心数量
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
void kmeans_parallel(std::vector<Pixel>& data,
                     std::vector<Pixel>& centroids,
                     int rank,
                     int size) {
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

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // 读取图像数据
    cv::Mat image = cv::imread("image.png", cv::IMREAD_GRAYSCALE);
    int WIDTH = image.cols;
    int HEIGHT = image.rows;
    std::vector<Pixel> data(WIDTH * HEIGHT);
    if (rank == 0) {
        for (int i = 0; i < WIDTH; ++i) {
            for (int j = 0; j < HEIGHT; ++j) {
                data[i * HEIGHT + j] = {i, j, static_cast<double>(image.at<uchar>(j, i)), 0};
            }
        }
    }

    // 广播数据给所有进程
    int data_size = data.size();
    MPI_Bcast(&data_size, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) { data.resize(data_size); }
    MPI_Bcast(data.data(), data_size * sizeof(Pixel), MPI_BYTE, 0, MPI_COMM_WORLD);

    // 初始化聚类中心
    std::vector<Pixel> centroids(K);
    if (rank == 0) {
        for (int i = 0; i < K; ++i) {
            centroids[i] = data[rand() % data.size()];
        }
    }

    // 广播聚类中心给所有进程
    MPI_Bcast(centroids.data(), centroids.size() * sizeof(Pixel), MPI_BYTE, 0, MPI_COMM_WORLD);

    // 执行串行K-Means聚类
    if (rank == 0) {
        std::vector<Pixel> serial_data = data;
        std::vector<Pixel> serial_centroids = centroids;
        kmeans_serial(serial_data, serial_centroids);
        save_result(serial_data, "kmeans_result_serial.txt");
    }

    // 执行并行K-Means聚类
    kmeans_parallel(data, centroids, rank, size);

    // 收集结果
    if (rank == 0) {
        std::vector<Pixel> final_data(WIDTH * HEIGHT);
        MPI_Gather(MPI_IN_PLACE, data.size() * sizeof(Pixel), MPI_BYTE, final_data.data(),
                   data.size() * sizeof(Pixel), MPI_BYTE, 0, MPI_COMM_WORLD);

        save_result(final_data, "kmeans_result_parallel.txt");
    }
    else {
        MPI_Gather(data.data(), data.size() * sizeof(Pixel), MPI_BYTE, nullptr, 0, MPI_BYTE, 0,
                   MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}
