# Local Automotive Named Entity Recognition (NER)

A lightweight, privacy-focused Named Entity Recognition model tailored for parsing automotive technical text (tickets, reports, emails). This project fine-tunes a **DistilBERT** model to run efficiently on local hardware (MacBook Air M1/M2/M3).

## 🚗 Problem Statement
Technical support tickets in the automotive industry contain unstructured text rich in entities like **Vehicle Models**, **Parts**, **Issues**, and **Dates**. 
Parsing this data locally is crucial for:
1.  **Privacy**: Sensitive customer or proprietary technical data never leaves the machine.
2.  **Offline Capability**: Can run in field service tools without internet access.
3.  **Cost**: Avoids per-token API costs of large LLMs.

## 🏗 Architecture
- **Model**: `distilbert-base-uncased` (Token Classification head).
- **Task**: NER (BIO tagging scheme).
- **Entities**:
    - `PERSON` (e.g., "John Doe")
    - `LOCATION` (e.g., "Boston Service Center")
    - `VEHICLE_MODEL` (e.g., "Ford F-150")
    - `VEHICLE_PART` (e.g., "radiator", "brake pad")
    - `ISSUE_TYPE` (e.g., "engine overheating")
    - `SOFTWARE_VERSION` (e.g., "v2.0")
    - `DATE_TIME` (e.g., "2023-10-12")

### Why DistilBERT?
- **Speed**: ~60% faster than BERT-base.
- **Size**: ~40% smaller parameter count, ideal for local memory (RAM) constraints.
- **Accuracy**: Retains ~97% of BERT's performance for extraction tasks.

## 🛠️ Project Structure

```
LocalNER/
├── generate_data.py   # Creates synthetic labeled dataset (automotive domain)
├── train.py           # Fine-tunes DistilBERT (mps/cpu support)
├── inference.py       # Runs prediction using the saved model
├── requirements.txt   # Dependencies
├── README.md          # Documentation
└── car_ner_model/     # (Created after training) Saved model artifacts
```

## 🚀 Installation

1.  **Clone the repository**:
    ```bash
    git clone <repo-url>
    cd LocalNER
    ```

2.  **Create a virtual environment**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: This project relies on `torch` and `transformers`. If on Apple Silicon, ensure you natively install PyTorch for MPS support if needed, though `pip install` usually handles it.*

## 🏃‍♂️ Usage

### 1. Generate Data
Create a synthetic dataset (`train.json`, `val.json`) with 1,000 samples.
```bash
python3 generate_data.py
```

### 2. Train Model
Fine-tune the model.
```bash
python3 train.py
```
- **Device**: Automatically builds for `mps` (Apple Silicon) if available, or `cpu`.
- **Output**: Saves the model to `./car_ner_model`.
- **Time**: ~2-4 minutes on M1/M2 MacBook Air.

### 3. Run Inference
Extract entities from your own text.
```bash
python3 inference.py
```

## 📝 Example

**Input**:
> "Mechanic John reported that the radiator in the Ford F-150 is leaking water at the Berlin Plant."

**Output**:

| ENTITY             | EXTRACTED TEXT      | CONFIDENCE |
|--------------------|---------------------|------------|
| PERSON             | John                | 0.99       |
| VEHICLE_PART       | radiator            | 0.98       |
| VEHICLE_MODEL      | Ford F-150          | 0.96       |
| ISSUE_TYPE         | leaking water       | 0.85       |
| LOCATION           | Berlin Plant        | 0.97       |

*(Note: The inference script handles sub-word merging, e.g., combining `##diator` + `ra` -> `radiator`).*

## 💭 Design Decisions
- **Synthetic Data**: We generated data because real automotive service tickets are proprietary. The `generate_data.py` script uses templates to simulate this variance.
- **Token Aggregation**: BERT models split words into sub-tokens. We implemented a manual aggregation strategy in `inference.py` to ensure clean, human-readable outputs instead of raw tokens.
- **Model Isolation**: The model is saved to a distinct `./car_ner_model` directory to prevent polluting the global cache and facilitate easy deployment (just copy the folder).

## ⚠️ Limitations & Next Steps
- **Vocabulary**: The synthetic generator has a limited vocabulary (names, parts). For production, fine-tune on real labeled ticket data.
- **Context**: DistilBERT has a 512-token limit. For very long reports, use a sliding window approach.
- **Next Step**: Wrap `inference.py` in a FastAPI service for easy integration with other tools.
