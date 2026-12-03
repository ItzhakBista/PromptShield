from datasets import load_dataset

dataset = load_dataset(
    "neuralchemy/Prompt-injection-dataset",
    name="core",
    revision="d7aaffe490e8704feba3c0444f5826a9ed1d3552"
)

print(dataset)
print(dataset["train"].column_names)
print(dataset["train"][0])
print(dataset["train"][1]["label"])