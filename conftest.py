import os

os.environ["SPENDRIGHT_NO_LLM"] = "1"  # tests never call a real model
