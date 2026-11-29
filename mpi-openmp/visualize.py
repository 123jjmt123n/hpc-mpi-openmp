import numpy as np
import matplotlib.pyplot as plt

# 读取结果文件
data = np.loadtxt('kmeans_result_mpi_openmp.txt')

# 提取坐标和聚类信息
x = data[:, 0]
y = data[:, 1]
clusters = data[:, 3]

# 可视化聚类结果
plt.figure(figsize=(10, 10))
scatter = plt.scatter(x, y, c=clusters, cmap='viridis', marker='.')
plt.colorbar(scatter)
plt.title('K-Means Clustering Result with MPI and OpenMP')
plt.xlabel('X Coordinate')
plt.ylabel('Y Coordinate')
plt.show()
