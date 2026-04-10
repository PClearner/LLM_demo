from llm_demo.generate import reference

if __name__ == "__main__":
    generator = reference(
        config_path="config/gpt_config.json",
        model_path="model_weight/gpt_model.pt",
    )

    while 1:
        inputs = input("user:")
        assistant = generator.generate(inputs)
        print("assistant:", assistant)
