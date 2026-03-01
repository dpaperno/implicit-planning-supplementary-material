# %%
import os

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

open(os.path.join(parent_dir, "data", "train", "specific_word_lines.json"))
# %%
