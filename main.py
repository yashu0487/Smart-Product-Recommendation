from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from surprise import Dataset, Reader
from surprise import SVD

print("Phase 2: Collaborative Filtering Models")

# 1) Item-Based Collaborative Filtering (k-NN)

print("\nTraining Item-Based k-NN Model...")

item_user_matrix = csr_matrix(user_item_matrix.T)

knn_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=5
)

knn_model.fit(item_user_matrix)

print("k-NN Model trained successfully")
#example
item_index = 0  # first item
distances, indices = knn_model.kneighbors(
    item_user_matrix[item_index],
    n_neighbors=5
)

print("Nearest item indices:", indices)
print("Similarity distances:", distances)

# 2)Matrix Factorization (SVD)
print("\nTraining SVD Model...")


print("SVD Model trained successfully")

# Convert user-item matrix to sparse format
user_item_sparse = csr_matrix(user_item_matrix)

svd_model = TruncatedSVD(
    n_components=50,
    random_state=42
)

# Fit the SVD model before transforming
svd_model.fit(user_item_sparse)

user_latent = svd_model.transform(user_item_sparse)

print("User latent matrix shape:", user_latent.shape)
print(user_latent[:2])
