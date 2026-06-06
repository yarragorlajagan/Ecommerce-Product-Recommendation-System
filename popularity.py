import pandas as pd
import argparse

def recommend_popular_items(items_csv, interactions_csv, keyword, top_n=5):
    # Load data
    items = pd.read_csv(items_csv)
    interactions = pd.read_csv(interactions_csv)

    # Merge interactions with items
    merged = interactions.merge(items, on='item_id', how='left')

    # Filter by keyword in title or description
    mask = merged['title'].str.contains(keyword, case=False, na=False) | \
           merged['description'].str.contains(keyword, case=False, na=False)
    filtered = merged[mask]

    if filtered.empty:
        print(f"No items found matching keyword '{keyword}'")
        return

    # Aggregate total and average ratings per item
    aggregated = (
        filtered.groupby(['item_id','title'])
        .agg(total_rating=('rating','sum'),
             average_rating=('rating','mean'),
             count=('rating','count'))
        .reset_index()
    )

    # Sort by total rating (most popular)
    aggregated = aggregated.sort_values(by='total_rating', ascending=False)

    print(f"\nTop {top_n} popular items for keyword '{keyword}':\n")
    print(aggregated.head(top_n))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--items_csv', type=str, default='items.csv')
    parser.add_argument('--interactions_csv', type=str, default='interactions.csv')
    parser.add_argument('--keyword', type=str, required=True)
    parser.add_argument('--n', type=int, default=5)
    args = parser.parse_args()

    recommend_popular_items(args.items_csv, args.interactions_csv, args.keyword, args.n)