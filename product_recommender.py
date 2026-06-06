"""
Product Recommendation System (simple, runnable)

Two modes:
  1) itemcf  - Item-based collaborative filtering (cosine similarity on item vectors)
  2) content - Content-based using TF-IDF on item text (optional: sentence-transformers)

Data expectations (CSV):
  interactions.csv -> columns: user_id, item_id, rating (rating optional; can be 1 for implicit)
  items.csv        -> columns: item_id, title, description

Usage examples:
  python product_recommender.py --mode itemcf --user_id 123 --n 10
  python product_recommender.py --mode content --user_id 123 --n 10
"""

import argparse
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import os

def load_data(interactions_path="interactions.csv", items_path="items.csv"):
    if not os.path.exists(interactions_path) or not os.path.exists(items_path):
        raise FileNotFoundError("Make sure interactions.csv and items.csv exist in working directory.")
    interactions = pd.read_csv(interactions_path)
    items = pd.read_csv(items_path)
    return interactions, items

# ---------------------------
# Collaborative Filtering (Item-based)
# ---------------------------
def build_item_user_matrix(interactions):
    """
    Build item x user sparse matrix.
    interactions: DataFrame with columns [user_id, item_id, rating]
    """
    users = interactions['user_id'].astype(str).unique()
    items = interactions['item_id'].astype(str).unique()
    user_map = {u: i for i, u in enumerate(users)}
    item_map = {it: i for i, it in enumerate(items)}

    rows = interactions['item_id'].astype(str).map(item_map).values
    cols = interactions['user_id'].astype(str).map(user_map).values
    data = interactions['rating'].fillna(1.0).values  # default 1 for implicit

    mat = csr_matrix((data, (rows, cols)), shape=(len(items), len(users)))
    return mat, item_map, user_map

def compute_item_similarities(item_user_mat, top_k=100):
    """
    Compute item-item cosine similarity matrix (dense-ish). For large catalogs use approximate methods.
    """
    # Normalize rows to unit length to speed up cosine similarity via dot product
    # Use sklearn cosine_similarity; may be memory heavy for big item counts
    sim = cosine_similarity(item_user_mat, dense_output=True)
    np.fill_diagonal(sim, 0.0)
    return sim

def recommend_itemcf(user_id, interactions, items, top_n=10, sim_matrix=None, item_map=None, user_map=None):
    """
    Given a user_id, return top_n recommended items using item-based CF.
    """
    # Ensure string maps
    interactions['user_id'] = interactions['user_id'].astype(str)
    interactions['item_id'] = interactions['item_id'].astype(str)
    user = str(user_id)

    if item_map is None or user_map is None or sim_matrix is None:
        item_user_mat, item_map, user_map = build_item_user_matrix(interactions)
        sim_matrix = compute_item_similarities(item_user_mat)

    if user not in user_map:
        # Cold user: return most popular items
        top_pop = interactions.groupby('item_id').size().sort_values(ascending=False).index.tolist()
        return items[items['item_id'].astype(str).isin(top_pop)].drop_duplicates('item_id').head(top_n)

    user_idx = user_map[user]
    # items the user has interacted with
    user_rows = interactions[interactions['user_id'] == user]['item_id'].astype(str).tolist()
    # map to indices, ignore unknown items
    interacted_idx = [item_map[i] for i in user_rows if i in item_map]
    if len(interacted_idx) == 0:
        # fallback: popular items
        top_pop = interactions.groupby('item_id').size().sort_values(ascending=False).index.tolist()
        return items[items['item_id'].astype(str).isin(top_pop)].drop_duplicates('item_id').head(top_n)

    # Score candidate items by summing similarities to interacted items
    scores = sim_matrix[interacted_idx].sum(axis=0)
    # zero out already interacted items
    scores[interacted_idx] = 0
    top_indices = np.argsort(scores)[::-1][:top_n]
    # map indices back to item_ids
    inv_item_map = {v: k for k, v in item_map.items()}
    top_item_ids = [inv_item_map[i] for i in top_indices if scores[i] > 0]
    return items[items['item_id'].astype(str).isin(top_item_ids)].drop_duplicates('item_id').head(top_n)

# ---------------------------
# Content-based Recommender (TF-IDF)
# ---------------------------
def build_tfidf(item_texts, max_features=20000, ngram_range=(1,2)):
    tf = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, stop_words='english')
    tfidf_matrix = tf.fit_transform(item_texts)
    return tf, tfidf_matrix

def recommend_content_based(user_id, interactions, items, tfidf_matrix, top_n=10):
    interactions['user_id'] = interactions['user_id'].astype(str)
    interactions['item_id'] = interactions['item_id'].astype(str)
    user = str(user_id)
    item_ids = items['item_id'].astype(str).tolist()
    id_to_index = {iid: idx for idx, iid in enumerate(item_ids)}

    if user not in interactions['user_id'].values:
        # cold user -> popular
        top_pop = interactions.groupby('item_id').size().sort_values(ascending=False).index.tolist()
        return items[items['item_id'].astype(str).isin(top_pop)].drop_duplicates('item_id').head(top_n)

    user_items = interactions[interactions['user_id'] == user]['item_id'].astype(str).tolist()
    user_item_indices = [id_to_index[i] for i in user_items if i in id_to_index]
    if len(user_item_indices) == 0:
        top_pop = interactions.groupby('item_id').size().sort_values(ascending=False).index.tolist()
        return items[items['item_id'].astype(str).isin(top_pop)].drop_duplicates('item_id').head(top_n)

    # build user profile as mean of TF-IDF vectors of items they've consumed
    user_profile = tfidf_matrix[user_item_indices].mean(axis=0)
    # compute similarity of user profile to all items
    sims = cosine_similarity(user_profile, tfidf_matrix).ravel()
    # zero out already seen
    sims[user_item_indices] = 0
    top_idx = np.argsort(sims)[::-1][:top_n]
    top_item_ids = [item_ids[i] for i in top_idx if sims[i] > 0]
    return items[items['item_id'].astype(str).isin(top_item_ids)].drop_duplicates('item_id').head(top_n)

# ---------------------------
# Utilities & CLI
# ---------------------------
def main(args):
    interactions, items = load_data(args.interactions, args.items)

    # Ensure textual field
    items['description'] = items.get('description', '')  # if missing
    items['title'] = items.get('title', '')

    if args.mode == 'itemcf':
        # build once for speed
        mat, item_map, user_map = build_item_user_matrix(interactions)
        sim = compute_item_similarities(mat)
        recs = recommend_itemcf(args.user_id, interactions, items, top_n=args.n,
                                sim_matrix=sim, item_map=item_map, user_map=user_map)
    elif args.mode == 'content':
        # create textual feature
        items['text'] = (items['title'].fillna('') + ' ') + items['description'].fillna('')
        tf, tfidf = build_tfidf(items['text'].tolist(), max_features=10000)
        recs = recommend_content_based(args.user_id, interactions, items, tfidf, top_n=args.n)
    else:
        raise ValueError("Unknown mode. Choose 'itemcf' or 'content'.")

    # pretty print
    if recs is None or recs.shape[0] == 0:
        print("No recommendations found.")
        return

    print(f"\nTop {args.n} recommendations for user {args.user_id} (mode={args.mode}):\n")
    # print id, title, maybe description snippet
    for i, row in recs.head(args.n).iterrows():
        print(f"- {row['item_id']} : {row.get('title','')}")
    print("\nDone.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, default="itemcf", help="itemcf or content")
    p.add_argument("--user_id", type=str, required=True, help="user id to recommend for")
    p.add_argument("--n", type=int, default=10, help="top N")
    p.add_argument("--interactions", type=str, default="interactions.csv")
    p.add_argument("--items", type=str, default="items.csv")
    args = p.parse_args()
    main(args)