import torch
from transformers import pipeline
import sys

# Load artifacts
MODEL_PATH = "./car_ner_model" 

def main():
    print(f"Loading model from {MODEL_PATH}...")
    try:
        # We explicitly set aggregation_strategy to None to get raw tokens for manual merging
        nlp = pipeline("ner", model=MODEL_PATH, tokenizer=MODEL_PATH, aggregation_strategy="none", device=-1)
    except Exception as e:
        print(f"Failed to load model: {e}")
        print("Did you run train.py?")
        sys.exit(1)

    print("\nModel loaded! Enter text to extract entities (Type 'q' to quit).")
    print("-" * 60)
    print(f"{'ENTITY':<20} | {'EXTRACTED TEXT':<25} | {'CONFIDENCE'}")
    print("-" * 60)

    while True:
        try:
            text = input("Input > ")
            if text.lower() == 'q':
                break
            
            if not text.strip():
                continue
            
            # Get raw results
            raw_results = nlp(text)
            
            if not raw_results:
                print("No entities found.")
                print("-" * 60)
                continue

            # Manual Merging Logic
            merged_entities = []
            if raw_results:
                # Start with the first token
                current_entity = raw_results[0]
                
                for i in range(1, len(raw_results)):
                    token_res = raw_results[i]
                    word = token_res['word']
                    
                    # Check if subword (starts with ##)
                    if word.startswith("##"):
                        # Merge with previous
                        current_entity['word'] += word[2:] # invalidates 'end' offset but we don't need it
                        # Average confidence or keep min? Let's take average for display
                        current_entity['score'] = (current_entity['score'] + token_res['score']) / 2
                    else:
                        # Append the finished entity and start new
                        merged_entities.append(current_entity)
                        current_entity = token_res
                
                # Append the last one
                merged_entities.append(current_entity)

            # Print table
            print("\n" + "-" * 60)
            print(f"{'ENTITY':<20} | {'EXTRACTED TEXT':<25} | {'CONFIDENCE'}")
            print("-" * 60)
            
            for ent in merged_entities:
                label = ent['entity']
                # Remove B- or I- prefix for cleaner display
                if label.startswith("B-") or label.startswith("I-"):
                    label = label[2:]
                
                word = ent['word']
                score = ent['score']
                print(f"{label:<20} | {word:<25} | {score:.2f}")
            
            print("-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
