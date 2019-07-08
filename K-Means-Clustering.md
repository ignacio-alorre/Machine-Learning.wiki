K-Means algorithms are extremely easy to implement and very efficient computationally speaking. But they are not very good to identify classes when dealing with in groups that do not have a spherical distribution shape.

The K-Means algorithms aims to find and group into classes those data points which have high similarity between them. In the terms of the algorithm, this similarity is understood as the opposite of the distance between Data Points. The closer the data points are, the more similar and more likely to belong to the same cluster they will be.

### Key Concepts

* Squared Euclidean Distance

The most commonly used distance in K-Means is the squared Euclidean distance. An example of this distance between two points x and y in m-dimensional space is:

img kmeans1

Here, j is the jth dimension (or feature column) of the sample points x and y.

* Cluster Inertia

Cluster inertia is the name given to the Sum of Squared Errors within the clustering context, and is represented as follows:

img kmeans2

Where μ(j) is the centroid for cluster j, and w(i,j) is 1 if the sample x(i) is in cluster j and 0 otherwise.

K-Means can be understood as an algorithm that will try to minimize the cluster inertia factor.

### Algorithm

1. To begin, we first select a number of classes/groups to use and randomly initialize their respective center points. To figure out the number of classes to use, it’s good to take a quick look at the data and try to identify any distinct groupings. The center points are vectors of the same length as each data point vector and are the “X’s” in the graphic above.

2. Each data point is classified by computing the distance between that point and each group center, and then classifying the point to be in the group whose center is closest to it.

3. Based on these classified points, we recompute the group center by taking the mean of all the vectors in the group.

4. Repeat these steps for a set number of iterations or until the group centers don’t change much between iterations. You can also opt to randomly initialize the group centers a few times, and then select the run that looks like it provided the best results.

### Hyperparameters

* **Number of clusters**: The number of clusters and centroids to generate.
* **Maximum iterations**: Maximum number of iteration for the algorithm during a single run.
* **Number initial**: The number of times the algorithm will be run with different centroid seeds. The final result will be the best output of the number defined of consecutives runs, in terms of inertia.

### Points to be Considered When Applying K-Means

* Features must be measured on the same scale, so it may be necessary to perform a z-score standardization or max-min scaling.

* Exploratory Data Analysis (EDA) is very helpful to have an overview of the data and determine if K-Means is the most appropiate algorithm.

* The minibatch method is very useful when there is a large number of columns, however, it is less accurate.

### How to Choose the Right K Number

Choosing the right number of clusters is one of the key points of the K-Means algorithm. To find this number there are some methods:

* Field knowledge
* Business decision
* Elbow Method (Preferred option since it relies on an analytical method backed with data)

**Elbow Method**

The elbow method is used for determining the correct number of clusters in a dataset. It works by plotting the ascending values of K versus the total error obtained when using that K.

img

The goal is to find the k that for each cluster will not rise significantly the variance

img

In this case, we will choose the k=3, where the elbow is located.

### K-Means Limitations

Although K-Means is a great clustering algorithm, it is most useful when we know beforehand the exact number of clusters and when we are dealing with spherical-shaped distributions.

The following picture show what we would obtain if we use K-means clustering in each dataset even if we knew the exact number of clusters beforehand:

img

###Pro
K-Means has the advantage that it’s pretty fast, as all we’re really doing is computing the distances between points and group centers; very few computations! It thus has a linear complexity O(n).

### Drawbacks:

* You have to select how many groups/classes there are. This isn’t always trivial and ideally with a clustering algorithm we’d want it to figure those out for us because the point of it is to gain some insight from the data. 

* K-means also starts with a random choice of cluster centers and therefore it may yield different clustering results on different runs of the algorithm. Thus, the results may not be repeatable and lack consistency. Other cluster methods are more consistent.

* Due to the nature of Euclidean distance, it is not a suitable algorithm when dealing with clusters that adopt non-spherical shapes.

K-Medians is another clustering algorithm related to K-Means, except instead of recomputing the group center points using the mean we use the median vector of the group. This method is less sensitive to outliers (because of using the Median) but is much slower for larger datasets as sorting is required on each iteration when computing the Median vector.

--------------------------------------------


**Sources:**
* https://towardsdatascience.com/the-5-clustering-algorithms-data-scientists-need-to-know-a36d136ef68
* https://towardsdatascience.com/unsupervised-machine-learning-clustering-analysis-d40f2b34ae7e