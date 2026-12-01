# My first Arabic RAG comparison sent me back to the dataset

I compared three retrieval configurations on the same 20 Arabic questions. Dense search led on context precision and answer relevance. Hybrid search with query decomposition led slightly on faithfulness and sometimes returned more passages.

Checking the source titles changed how I read those scores. The 20 questions came from three article titles. Only one matched a title in the first 500 cached Wikipedia articles. Other articles could still contain the evidence.

My next benchmark check is to trace each question to a passage that supports the answer. That gives me a better basis for comparing the retrievers. I also want a fixed context budget across configurations.

[Saved ablation results](https://github.com/OoFa99/ArRAG-Eval/blob/main/reports/ablation_table.md)
