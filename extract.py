from datasets import load_dataset
import pandas as pd
import json

ds = load_dataset('allenai/WildChat-1M', split='train').shuffle(seed=13).select(range(50000))
df = ds.to_pandas()

with open('data/raw/wildchat.jsonl', 'w', encoding='utf-8') as f:
    for r in df.to_dict(orient='records'):
        f.write(json.dumps(r, default=str, ensure_ascii=False) + '\n')

print('Successfully saved 50,000 rows!')
