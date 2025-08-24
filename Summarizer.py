# Before you run it, install these:
# pip install torch
# pip install transformers
# pip install sentencepiece

# 1. First, we import all the tools we'll need.
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer
import sys


# 2. This summarizez the text.
def summarize_text(text: str, max_length: int = 150, min_length: int = 40):
    """
    Summarizes a given text with a pre-trained T5 model.

    Args:
        text (str): The text to summarize.
        max_length (int): Max summary length.
        min_length (int): Min summary length.

    Returns:
        str: The generated summary.
    """
    try:
        # Check if the text is long enough.
        if not text or len(text) < 100:
            return "Text is too short to summarize."

        # 3. Load the model and its tokenizer.
        model_name = "t5-small"
        tokenizer = T5Tokenizer.from_pretrained(model_name)
        model = T5ForConditionalGeneration.from_pretrained(model_name)

        # 4. Format the text for the model.
        input_text = "summarize: " + text

        # 5. Turn the text into numbers the model can read.
        encoded_input = tokenizer.encode(input_text, return_tensors="pt", max_length=512, truncation=True)

        # 6. Generate the summary.
        summary_ids = model.generate(
            encoded_input,
            max_length=max_length,
            min_length=min_length,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True
        )

        # 7. Convert the numbers back into text.
        summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

        return summary

    except Exception as e:

        print(f"An error occurred: {e}", file=sys.stderr)
        return "Failed to generate summary."


# 8. This part runs the whole thing when you launch the script.
if __name__ == "__main__":
    print("--------------------------------------------------")
    print("Text Summarizer")
    print("--------------------------------------------------")
    print("Enter your text below. Hit Enter twice when you're done.")

    # Get the user's input in a list.
    user_lines = []
    while True:
        line = input()
        if not line:
            break
        user_lines.append(line)

    # Combine the lines.
    user_text = " ".join(user_lines)

    # Generate and print the summary.
    if user_text:
        print("\nGenerating summary...")
        generated_summary = summarize_text(user_text)

        print("\nGenerated Summary:")
        print("-" * 50)
        print(generated_summary)
    else:
        print("\nNo text was entered.")