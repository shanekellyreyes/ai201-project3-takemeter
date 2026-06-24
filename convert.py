import csv
import json

# 1. Load the JSON data
with open('dataset.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 2. Define the exact columns the notebook expects
# 'text' and 'label' are required; the rest are useful notes
fieldnames = ['text', 'label', 'thread_title', 'agent_reasoning']

# 3. Write directly to the CSV file
with open('r_movies_dataset.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    
    # Write the header row
    writer.writeheader()
    
    # Map 'suggested_label' to 'label' on the fly and write rows
    for item in data:
        writer.writerow({
            'text': item.get('text', ''),
            'label': item.get('suggested_label', ''),
            'thread_title': item.get('thread_title', ''),
            'agent_reasoning': item.get('agent_reasoning', '')
        })

print(f"Success! Converted {len(data)} rows and saved to r_movies_dataset.csv without any external dependencies.")