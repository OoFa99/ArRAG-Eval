# If search returns A, A, B, what is Recall@2?

When A and B are the two relevant documents, Recall@2 is 0.5. The first two positions contain just one distinct relevant document. I turned that example into a test in ArRAG-Eval so duplicate results cannot inflate recall. Other cases cover empty results and cutoffs beyond the list.

GitHub Actions runs the offline suite on pushes and pull requests. I also run a live smoke test using a tiny Arabic corpus. It indexes the fixture in a temporary Qdrant collection, checks that search finds the expected passage, and confirms that Ollama returns an answer.

These tests let me check the recall calculation and the connections between services independently.

[Test suite](https://github.com/OoFa99/ArRAG-Eval/tree/main/tests)
