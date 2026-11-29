import numpy as np
import matplotlib.pyplot as plt

# 读取结果文件
def read_result(file):
    data = np.loadtxt(file)
    x = data[:, 0].astype(int)
    y = data[:, 1].astype(int)
    clusters = data[:, 3].astype(int)
    return x, y, clusters

# 可视化结果
def visualize_results(serial_file, parallel_file):
    x_serial, y_serial, clusters_serial = read_result(serial_file)
    x_parallel, y_parallel, clusters_parallel = read_result(parallel_file)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 生成随机图像数据用于可视化
    image = np.random.randint(0, 256, (1666, 1667))

    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image')
    
    scatter = axes[1].scatter(x_serial, y_serial, c=clusters_serial, cmap='viridis', marker='.')
    axes[1].set_title('Serial K-Means')
    plt.colorbar(scatter, ax=axes[1])
    
    scatter = axes[2].scatter(x_parallel, y_parallel, c=clusters_parallel, cmap='viridis', marker='.')
    axes[2].set_title('Parallel K-Means (OpenMP)')
    plt.colorbar(scatter, ax=axes[2])
    
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    
    plt.show()

# 可视化结果
visualize_results('kmeans_result_serial.txt', 'kmeans_result_parallel.txt')
