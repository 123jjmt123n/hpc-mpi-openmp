# Parallel K-Means Image Clustering (OpenMP / MPI / MPI + OpenMP)

High-performance computing course project. Grayscale image pixels are clustered with K-Means (K = 4, using pixel position and intensity), parallelized three ways, and compared against a serial version.

| Folder | Approach |
|---|---|
| `openmp-kmeans/` | C++ with OpenMP: serial vs multi-threaded K-Means on a 500×500 image, plus a Python script to plot the clusters |
| `mpi-openmp/` | C++ hybrid: MPI splits the pixels across processes, and OpenMP threads inside each process; reads images with OpenCV |
| `mpi-python/` | Python with `mpi4py`: distributed K-Means on a Landsat satellite image |

## Build and run

```bash
# OpenMP
g++ -O2 -fopenmp openmp-kmeans/kmeans_openmp.cpp -o kmeans_omp
OMP_NUM_THREADS=8 ./kmeans_omp

# MPI + OpenMP (needs OpenCV)
mpicxx -O2 -fopenmp mpi-openmp/hybrid.cpp -o hybrid `pkg-config --cflags --libs opencv4`
mpirun -np 4 ./hybrid

# mpi4py
mpiexec -n 4 python mpi-python/mpi_image.py
```
