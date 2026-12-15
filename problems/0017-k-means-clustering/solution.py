import numpy as np

def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    points_arr = np.array(points, dtype=float)
    centroids = np.array(initial_centroids, dtype=float)
    
    for _ in range(max_iterations):
        distances = np.linalg.norm(points_arr[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        
        new_centroids = np.copy(centroids)
        for i in range(k):
            cluster_points = points_arr[labels == i]
            if len(cluster_points) > 0:
                new_centroids[i] = np.mean(cluster_points, axis=0)
                
        if np.allclose(centroids, new_centroids):
            centroids = new_centroids
            break
            
        centroids = new_centroids
        
    return [tuple(np.round(c, 4).tolist()) for c in centroids]