
import json
import argparse

def decode_first_line(input_path, output_path):
    # Read the first line
    with open(input_path, "r", encoding="utf-8") as f:
        first_line = f.readline()

    if not first_line:
        raise ValueError("Input JSONL file is empty.")

    # Decode the main JSON object
    data = json.loads(first_line)

    # Decode nested supplement JSON string
    if "supplement" in data and isinstance(data["supplement"], str):
        data["supplement"] = json.loads(data["supplement"])

    # Export as formatted JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    print(f"Decoded JSON saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Input JSONL file path")
    parser.add_argument("output", help="Output JSON file path")

    args = parser.parse_args()

    decode_first_line(args.input, args.output)
