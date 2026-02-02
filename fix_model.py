import zipfile
import json
import os
import shutil

original_model = 'best_rice_model.keras'
fixed_model = 'fixed_rice_model.keras'

print(f"Fixing {original_model}...")

# Create a temporary directory for extraction
extract_dir = 'temp_model_extract'
if os.path.exists(extract_dir):
    shutil.rmtree(extract_dir)
os.makedirs(extract_dir)

try:
    with zipfile.ZipFile(original_model, 'r') as z_in:
        z_in.extractall(extract_dir)
    
    config_path = os.path.join(extract_dir, 'config.json')
    if os.path.exists(config_path):
        print("Found config.json, patching...")
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Recursive function to remove quantization_config
        def clean_config(obj):
            if isinstance(obj, dict):
                if 'quantization_config' in obj:
                    print("Removing quantization_config key")
                    obj.pop('quantization_config')
                for key, value in obj.items():
                    clean_config(value)
            elif isinstance(obj, list):
                for item in obj:
                    clean_config(item)
        
        clean_config(config)
        
        with open(config_path, 'w') as f:
            json.dump(config, f)
    else:
        print("Warning: config.json not found in model archive")

    # Repack into a new zip file
    # shutil.make_archive creates a zip file, but we need to ensure structure is flat relative to extract_dir
    print(f"Creating {fixed_model}...")
    with zipfile.ZipFile(fixed_model, 'w', zipfile.ZIP_DEFLATED) as z_out:
        for root, dirs, files in os.walk(extract_dir):
            for file in files:
                file_path = os.path.join(root, file)
                # Compute relative path for zip entry
                arcname = os.path.relpath(file_path, extract_dir)
                z_out.write(file_path, arcname)
    
    print("Done!")

finally:
    # Cleanup
    if os.path.exists(extract_dir):
        shutil.rmtree(extract_dir)
