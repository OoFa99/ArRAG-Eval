from dotenv import load_dotenv
from src.config import BASELINE_CONFIG
from src.data.corpus_download import load_arcd, load_wikipedia
from src.data.wikipedia_index import open_wikipedia_index, prepare_wikipedia_index
from src.agent.pipeline import ArRAGPipeline
from src.evaluation.result_files import OUTPUTS_DIR, write_results

# Load environment variables
load_dotenv()

# 1. Load data
arcd = load_arcd()
wiki = load_wikipedia(corpus_size=500)  # Small for testing

# 2. Create the Qdrant store and index articles
config = BASELINE_CONFIG
config.corpus_size = 500
config.num_test_samples = 20

index = prepare_wikipedia_index(wiki, config)
vector_store = open_wikipedia_index(index, config)

# 3. Create pipeline (LLM calls run against local Ollama — config.llm_model,
#    default "qwen3:4b" — no API key needed)
print(f"Using Ollama model: {config.llm_model} @ {config.ollama_host}")
print("Make sure `ollama serve` is running and you've pulled the model:")
print(f"  ollama pull {config.llm_model}")

pipeline = ArRAGPipeline(
    config=config,
    vector_store=vector_store,
)

# 4. Run evaluation
test_data = arcd["validation"][:20]
results = pipeline.run_batch(test_data["question"])

# 5. Save outputs
outputs_path = OUTPUTS_DIR / "baseline_outputs.json"
write_results(outputs_path, results)

print(f"✓ Complete. Review {outputs_path} manually.")
print("Qdrant Stats:", vector_store.get_stats())
