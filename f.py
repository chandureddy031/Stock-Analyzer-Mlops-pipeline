import os

PROJECT_STRUCTURE = {
    "stock-lstm": {
        "data": {
            "stock.csv": ""
        },
        "config": {
            "config.yaml": ""
        },
        "model": {
            "artifacts": {
                "model.pkl": ""
            }
        },
        "src": {
            "data_injection.py": "",
            "data_validation.py": "",
            "data_preprocessing.py": "",
            "feature_engineering.py": "",
            "data_modeling.py": "",
            "model_training.py": "",
            "model_evaluation.py": "",
            "model_inference.py": ""
        },
        "ui": {
            "templates": {
                "index.html": ""
            },
            "static": {
                "css": {
                    "style.css": ""
                }
            }
        },
        "app.py": "",
        "requirements.txt": "",
        "README.md": ""
    }
}


def create_structure(base_path, structure):
    for name, content in structure.items():
        path = os.path.join(base_path, name)

        if isinstance(content, dict):
            os.makedirs(path, exist_ok=True)
            create_structure(path, content)
        else:
            os.makedirs(base_path, exist_ok=True)
            with open(path, "w") as f:
                f.write(content)


if __name__ == "__main__":
    create_structure(".", PROJECT_STRUCTURE)
    print("✅ stock-lstm project structure created successfully")
