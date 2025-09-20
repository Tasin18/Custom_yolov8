# import sys
# from pathlib import Path

# # Add the parent directory of 'ultralytics' to sys.path
# sys.path.insert(0, str(Path(__file__).parent))

# from ultralytics.ultralytics.nn.tasks import yaml_model_load, parse_model

# if __name__ == "__main__":
#     # Load the YAML config
#     yaml_path = "custom_model.yaml"
#     model_dict = yaml_model_load(yaml_path)


#     # Build the model
#     model, _ = parse_model(model_dict, ch=3, verbose=True)
#     print(model)