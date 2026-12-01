# What it took to run Arabic embeddings on a 4 GB GPU

A local ArRAG-Eval test run on Windows stopped at an import error. I resolved the dependency conflicts, locked the Python 3.12 dependencies, and split the install into groups for experiments, tests, and notebooks. I verified the setup from scratch.

Then I tested the embedding model, multilingual-e5-small, on a GTX 1650 Ti. It produced two 384-dimensional vectors from Arabic text on CUDA. PyTorch recorded 450 MiB of peak allocated GPU memory for that specific check.

I kept CUDA in a separate environment. The standard setup can run on a CPU, and a startup command checks Ollama, Qdrant, and the dataset cache before an experiment.

[Local setup and GPU verification](https://github.com/OoFa99/ArRAG-Eval#run-locally)
