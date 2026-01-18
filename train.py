import json
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForTokenClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorForTokenClassification
)
import evaluate

# Configuration
MODEL_CHECKPOINT = "distilbert-base-uncased"
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5

# Entities Map (Must match generate_data.py)
ENTITIES = [
    "PERSON",
    "LOCATION",
    "VEHICLE_MODEL",
    "VEHICLE_PART",
    "SOFTWARE_VERSION",
    "ISSUE_TYPE",
    "DATE_TIME"
]
# BIO format
LABEL_LIST = ["O"]
for e in ENTITIES:
    LABEL_LIST.append(f"B-{e}")
    LABEL_LIST.append(f"I-{e}")

id2label = {i: label for i, label in enumerate(LABEL_LIST)}
label2id = {label: i for i, label in enumerate(LABEL_LIST)}

def load_data(file_path):
    with open(file_path, 'r') as f:
        data = [json.loads(line) for line in f]
    return Dataset.from_list(data)

def main():
    # 1. Load Data
    print("Loading data...")
    try:
        train_dataset = load_data("train.json")
        val_dataset = load_data("val.json")
    except FileNotFoundError:
        print("Error: train.json or val.json not found. Run generate_data.py first.")
        return

    # 2. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

    # 3. Alignment Function
    # We need to tokenize inputs and align labels because BERT distincts subwords
    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True)

        labels = []
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    # New word start
                    label_ids.append(label2id[label[word_idx]])
                else:
                    # Subword
                    label_ids.append(-100)
                previous_word_idx = word_idx
            labels.append(label_ids)

        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    tokenized_train = train_dataset.map(tokenize_and_align_labels, batched=True)
    tokenized_val = val_dataset.map(tokenize_and_align_labels, batched=True)

    # 4. Model
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_CHECKPOINT, 
        num_labels=len(LABEL_LIST), 
        id2label=id2label, 
        label2id=label2id
    )
    model.to(device)

    # 5. Metrics
    seqeval = evaluate.load("seqeval")
    
    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)

        true_predictions = [
            [LABEL_LIST[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [LABEL_LIST[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]

        results = seqeval.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"],
        }

    # 6. Training Arguments
    args = TrainingArguments(
        output_dir="car_ner_model",
        eval_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        save_strategy="no", # Save manually or at end to save space
        use_mps_device=(device == "mps")
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()
    
    print("Saving model...")
    trainer.save_model("car_ner_model")
    print("Done!")

if __name__ == "__main__":
    main()
