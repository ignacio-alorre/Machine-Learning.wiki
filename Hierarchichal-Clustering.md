Hierarchichal clustering is an alternative to prototyope-based clustering algorithms. The main advantage of Hierarchichal clustering is that we do not need to specify the number of clusters, it will find it by itself. In addition, it enables the plotting of dendograms. Dendograms are visualizations of a binary hierarchichal clustering.

img

Observations that fuse at the bottom are similar, while those that are at the top are quite different. With dendograms, conclusions are made based on the location of the vertical axis rather than on the horizontal one.

**Kinds of Hierarchical Clustering**

There are two approaches to this type of clustering: Aglomerative and divisive.

* **Divisive**: this method starts by gathering all data points in one single cluster. Then, it will split the cluster iteratively into smaller ones until each one of them contains only one sample.

* **Agglomerative**: this method starts with each sample being a different cluster and then merging them by the ones that are closer from each other until there is only one cluster.

### Single Linkage & Complete Linkage [Wrap this inside agglomerative]

These are the most common algorithms used for agglomerative hierarchichal clustering.

img

**Single Linkage**

As being an agglomerative algorithm, single linkage starts by assuming that each sample point is a cluster. Then, it computes the distances between the most similar members for each pair of clusters and merge the two clusters for which the distance between the most similar members is the smallest.

img

**Complete Linkage**

Although being similar to its brother (single linkage) its philosophy is exactly the opposite, it compares the most dissimilar Data Points of a pair of clusters to perform the merge.

**Advantages of Hierarchichal Clustering**

* The resulting hierarchichal representations can be very informative.
* Dendograms provide an interesting and informative way of visualization.
* They are specially powerful when the dataset comtains real hierarchichal relationships.

**Disadvantages of Hierarchichal Clustering**

* They are very sensitive to outliers and, in their presence, the model performance decreases significantly.
* They are very expensive, computationally speaking.

Sources:
* https://towardsdatascience.com/unsupervised-machine-learning-clustering-analysis-d40f2b34ae7e
* https://towardsdatascience.com/the-5-clustering-algorithms-data-scientists-need-to-know-a36d136ef68
