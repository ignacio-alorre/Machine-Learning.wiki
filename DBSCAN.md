**Density Based Spatial Clustering of Applications with Noise (DBSCAN)** is a density-based clustering non-parametric algorithm. Given a set of points in some space, it groups in the same cluster points that are closely packed together (points with many nearby neighbours), marking as outliers points that lie alone in low-density regions (whose nearest neighbours are too far away)

<img src="/ignacio-alorre/ML-Master-Clustering/blob/master/_Images/dbscan/dbscan1.png" alt="dbscan1" width="400"/>

Input:

* **Set of points**: Data Set to be clustered
* **Neighbourhood N**: Used to set the cutoff distance for similarity
* **minpts**: Value at which a neighbourhood of points is consider dense

Output:

* Collection of clusters where each cluster is a high density region in the search base (N, minpts)

Each object is represented as a numerical point (for example [3,12]) in some space.
The Neighbourhood of a point is the set of all points that are within the distance N

<img src="/ignacio-alorre/ML-Master-Clustering/blob/master/_Images/dbscan/dbscan2.png" alt="dbscan2" width="400"/>

Each point is labelled as:
* **Core Point**: This type of points has at least minpts in their neighbourhood
* **Border Point**: This are non Core Points, which has at least a Core Point within their neighbourhood
* **Noise Point**: Is neither a Core or Border Point. They represent outliers.

<img src="/ignacio-alorre/ML-Master-Clustering/blob/master/_Images/dbscan/dbscan3.png" alt="dbscan3" width="400"/>

Algorithm:

1. DBSCAN begins with an arbitrary starting data point that has not been visited. The neighborhood of this point is extracted using a distance epsilon ε (All points which are within the ε distance are neighborhood points).

2. If there are a sufficient number of points (according to minPoints) within this neighborhood then the clustering process starts and the current data point becomes the first point in the new cluster. Otherwise, the point will be labeled as noise (later this noisy point might become the part of the cluster). In both cases that point is marked as “visited”.

3. For this first point in the new cluster, the points within its ε distance neighborhood also become part of the same cluster. This procedure of making all points in the ε neighborhood belong to the same cluster is then repeated for all of the new points that have been just added to the cluster group.

4. This process of steps 2 and 3 is repeated until all points in the cluster are determined i.e all points within the ε neighborhood of the cluster have been visited and labelled.

5. Once we’re done with the current cluster, a new unvisited point is retrieved and processed, leading to the discovery of a further cluster or noise. This process repeats until all points are marked as visited. Since at the end of this all points have been visited, each point well have been marked as either belonging to a cluster or being noise.

gif

TODO: Merge both versions of Pros/Cons:

DBSCAN poses some great advantages over other clustering algorithms. Firstly, it does not require a pe-set number of clusters at all. It also identifies outliers as noises unlike mean-shift which simply throws them into a cluster even if the data point is very different. Additionally, it is able to find arbitrarily sized and arbitrarily shaped clusters quite well.

The main drawback of DBSCAN is that it doesn’t perform as well as others when the clusters are of varying density. This is because the setting of the distance threshold ε and minPoints for identifying the neighborhood points will vary from cluster to cluster when the density varies. This drawback also occurs with very high-dimensional data since again the distance threshold ε becomes challenging to estimate.

Benefits:
* This algorithm can discover any number of clusters
* Can find clusters of variant sizes and shapes
* The algorithm can detect and ignore outliers

Drawbacks
* Sensitive to parameter choice (N, minpts). For example, in the case N is too small, a sparse cluster will be labelled as noise. However if N is too large, dense clusters may be merged together.

<img src="/ignacio-alorre/ML-Master-Clustering/blob/master/_Images/dbscan/dbscan4.png" alt="dbscan4" width="400"/>


**Sources:**<br>
* https://towardsdatascience.com/the-5-clustering-algorithms-data-scientists-need-to-know-a36d136ef68
* https://www.youtube.com/watch?v=5E097ZLE9Sg
* https://en.wikipedia.org/wiki/DBSCAN
