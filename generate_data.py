import json
import random

# Entities to generate (Must match train.py)
ENTITIES = [
    "PERSON",
    "LOCATION",
    "VEHICLE_MODEL",
    "VEHICLE_PART",
    "SOFTWARE_VERSION",
    "ISSUE_TYPE",
    "DATE_TIME"
]

# Sample data sources
NAMES = [
    "John Doe", "Jane Smith", "Mike Ross", "Sarah Connor", "Ali Hassan", "Chen Wei", "Emily Blunt", 
    "Rick Deckard", "Ellen Ripley", "Bruce Wayne", "Clark Kent", "Diana Prince", "Wade Wilson"
]
LOCATIONS = [
    "Boston Service Center", "New York HQ", "Berlin Plant", "Tokyo Office", "Detroit Lab", "Garage A",
    "London Workshop", "San Francisco Bay Hub", "Dubai Facility", "Main Warehouse", "Building 4"
]
VEHICLES = [
    "Ford F-150", "Tesla Model 3", "Toyota Camry", "Honda Civic", "BMW X5", "Audi Q7", 
    "Mercedes C-Class", "Rivian R1T", "Chevy Bolt", "Porsche 911"
]
PARTS = [
    "radiator", "brake pad", "transmission", "headlight", "alternator", "piston", 
    "exhaust pipe", "windshield", "battery", "suspension", "steering wheel", "clutch", 
    "fuel pump", "spark plug"
]
VERSIONS = [
    "v1.2.3", "v2.0", "Beta 5.1", "RC-3", "build 9942", "OS 4.5", "Gen-3 Firmware", "v4.0.1"
]
ISSUES = [
    "brake failure", "engine overheating", "battery drainage", "screen freeze", "alignment issue", 
    "sensor malfunction", "oil leak", "tire pressure low", "connection timeout", "boot loop",
    "rattling noise", "rust corrosion"
]
DATES = [
    "2023-10-12", "Monday morning", "2 PM tomorrow", "Jan 1st", "2024-05-20 14:00", "yesterday",
    "next Friday", "2023-12-25", "last night"
]

# Templates for synthetic sentences
TEMPLATES = [
    "Mechanic {PERSON} reported {ISSUE_TYPE} on the {VEHICLE_MODEL} at the {LOCATION} on {DATE_TIME}.",
    "Testing {SOFTWARE_VERSION} revealed {ISSUE_TYPE} in {VEHICLE_MODEL}.",
    "{DATE_TIME}: {PERSON} fixed {ISSUE_TYPE} at {LOCATION}.",
    "Please check {VEHICLE_MODEL} for {ISSUE_TYPE}. Sent by {PERSON} from {LOCATION}.",
    "Update to {SOFTWARE_VERSION} caused {ISSUE_TYPE} on {DATE_TIME}.",
    "{LOCATION} team found {ISSUE_TYPE} in {VEHICLE_MODEL} running {SOFTWARE_VERSION}.",
    "The {VEHICLE_PART} in the {VEHICLE_MODEL} needs replacement due to {ISSUE_TYPE}.",
    "{PERSON} inspected the {VEHICLE_PART} and found {ISSUE_TYPE}.",
    "Part order: {VEHICLE_PART} for {VEHICLE_MODEL} needed by {DATE_TIME}.",
    "Warning: {ISSUE_TYPE} detected in {VEHICLE_PART} after strictly installing {SOFTWARE_VERSION}.",
    "{LOCATION}: {VEHICLE_PART} failure on {DATE_TIME}.",
]

def generate_sentence():
    template = random.choice(TEMPLATES)
    
    # Create a dictionary of entities for this sentence
    data = {
        "PERSON": random.choice(NAMES),
        "LOCATION": random.choice(LOCATIONS),
        "VEHICLE_MODEL": random.choice(VEHICLES),
        "VEHICLE_PART": random.choice(PARTS),
        "SOFTWARE_VERSION": random.choice(VERSIONS),
        "ISSUE_TYPE": random.choice(ISSUES),
        "DATE_TIME": random.choice(DATES)
    }
    
    # Tokenize the template and fill in.
    
    final_tokens = []
    final_tags = []
    
    # 1. Split template semi-smartly to preserve tokens
    # We add spaces around punctuation to help splitting
    template_parts = template.replace('.', ' .').replace(',', ' ,').replace(':', ' :').split()
    
    for part in template_parts:
        # Check if part contains an entity placeholder (e.g. "{PERSON}")
        entity_type = None
        
        for et in ENTITIES:
            if f"{{{et}}}" in part:
                entity_type = et
                break
        
        if entity_type:
            # The filler text (e.g. "John Doe")
            filler = data[entity_type]
            # Split filler into words
            filler_tokens = filler.split()
            
            # Add tokens with B- and I- tags
            for i, tok in enumerate(filler_tokens):
                final_tokens.append(tok)
                if i == 0:
                    final_tags.append(f"B-{entity_type}")
                else:
                    final_tags.append(f"I-{entity_type}")
        else:
            # Regular word
            if part.strip():
                final_tokens.append(part)
                final_tags.append("O")
                
    return final_tokens, final_tags

def main():
    dataset = []
    # Increased to 1000 samples
    for _ in range(1000): 
        tokens, tags = generate_sentence()
        dataset.append({"tokens": tokens, "ner_tags": tags})
        
    # Manual split to avoid sklearn dependency
    split_idx = int(len(dataset) * 0.8)
    train_data = dataset[:split_idx]
    val_data = dataset[split_idx:]
    
    # Save as JSON lines
    with open("train.json", "w") as f:
        for item in train_data:
            f.write(json.dumps(item) + "\n")
            
    with open("val.json", "w") as f:
        for item in val_data:
            f.write(json.dumps(item) + "\n")
    
    print(f"Generated {len(train_data)} training and {len(val_data)} validation samples.")
    print("Saved to train.json and val.json")

if __name__ == "__main__":
    main()
