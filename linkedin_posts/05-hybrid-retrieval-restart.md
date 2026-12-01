# Hybrid search returned five results from three passages

I searched for Cairo after reopening a Qdrant collection in ArRAG-Eval. The same passage could appear twice because dense search used the saved chunk ID and BM25 used Qdrant’s point ID after a restart. The ranking code treated those IDs as different passages.

When both searches find a passage, its combined score should reflect both rankings. I made both searches use the same chunk ID, rebuilt BM25 from every page, and gave tied results a consistent order.

I reran the three-passage test with fixed embeddings. The top result now scores 0.03279 before and after reopening. The test also checks that all three results keep the same order and scores.

[Restart regression test](https://github.com/OoFa99/ArRAG-Eval/blob/main/tests/test_qdrant_restart.py)
