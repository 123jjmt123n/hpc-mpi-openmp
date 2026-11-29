from mpi4py import MPI
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.cluster import KMeans

# 读取图像数据
def load_image(image_path):
    image = Image.open(image_path).convert('L')
    image = np.array(image)
    return image

# 将图像数据转换为像素列表
def image_to_pixels(image):
    pixels = []
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            pixels.append([i, j, image[i, j]])
    return np.array(pixels)

# 并行 K-Means 聚类算法
def kmeans_parallel(pixels, n_clusters=4, max_iter=100):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    # 分割数据到不同的进程
    local_pixels = np.array_split(pixels, size)[rank]
    
    # 初始化 K-Means 模型
    kmeans = KMeans(n_clusters=n_clusters, max_iter=max_iter, random_state=0)
    kmeans.fit(local_pixels)
    
    # 收集聚类中心和标签
    all_centroids = comm.gather(kmeans.cluster_centers_, root=0)
    all_labels = comm.gather(kmeans.labels_, root=0)
    
    if rank == 0:
        # 合并聚类中心和标签
        centroids = np.vstack(all_centroids)
        labels = np.concatenate(all_labels)
        return labels, centroids
    else:
        return None, None

# 可视化聚类结果
def visualize_results(image, labels, width, height):
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))

    ax.imshow(image, cmap='gray')
    ax.set_title('Original Image')

    image_labels = labels.reshape((width, height))
    ax.imshow(image_labels, cmap='viridis', alpha=0.5)

    ax.set_xticks([])
    ax.set_yticks([])

    plt.show()

def main():
    image_path = 'landsat_image.png'  # 替换为实际的图像路径
    image = load_image(image_path)
    pixels = image_to_pixels(image)

    # 执行并行 K-Means 聚类
    labels, _ = kmeans_parallel(pixels)

    if labels is not None:
        # 可视化结果
        visualize_results(image, labels, image.shape[0], image.shape[1])

if __name__ == "__main__":
    main()
