# helper_save_class_indices.py
# After training, save mapping using train_gen.class_indices (example snippet)
import json
mapping = {'A':0,'B':1}  # replace with actual train_gen.class_indices
with open('models/class_indices.json','w') as f:
    json.dump(mapping,f)
