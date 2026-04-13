import pandas as pd
import os

def get_mapping():
    df = pd.read_csv('data/chinese_mnist.csv')
    mapping = df[['code', 'character']].drop_duplicates().sort_values('code')
    print("Chinese Mapping:")
    print(mapping)
    return mapping

if __name__ == "__main__":
    if os.path.exists('data/chinese_mnist.csv'):
        get_mapping()
    else:
        print("Dataset not found")
