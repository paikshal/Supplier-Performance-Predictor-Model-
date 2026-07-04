import os
import json

def extract_notebook_content(filepath):
    extracted_text = []
    extracted_text.append(f"\n{'='*50}\nNotebook: {filepath}\n{'='*50}\n")
    with open(filepath, 'r', encoding='utf-8') as f:
        try:
            nb = json.load(f)
        except json.JSONDecodeError:
            return ""
        
        for idx, cell in enumerate(nb.get('cells', [])):
            if cell.get('cell_type') == 'markdown':
                source = cell.get('source', [])
                extracted_text.append(f"\n--- Markdown Cell {idx+1} ---\n")
                if isinstance(source, list):
                    extracted_text.append("".join(source))
                else:
                    extracted_text.append(str(source))
            elif cell.get('cell_type') == 'code':
                outputs = cell.get('outputs', [])
                if outputs:
                    extracted_text.append(f"\n--- Code Output Cell {idx+1} ---\n")
                for output in outputs:
                    if output.get('output_type') == 'stream':
                        text = output.get('text', [])
                        if isinstance(text, list):
                            extracted_text.append("".join(text))
                        else:
                            extracted_text.append(str(text))
                    elif output.get('output_type') in ('execute_result', 'display_data'):
                        data = output.get('data', {})
                        text = data.get('text/plain', [])
                        if isinstance(text, list):
                            extracted_text.append("".join(text))
                        else:
                            extracted_text.append(str(text))
    
    return "\n".join(extracted_text)

def main():
    all_text = []
    for filename in os.listdir('.'):
        if filename.endswith('.ipynb'):
            text = extract_notebook_content(filename)
            if text:
                all_text.append(text)
    
    final_text = "\n".join(all_text)
    
    with open('main.txt', 'w', encoding='utf-8') as f:
        f.write(final_text)
    print("Extraction complete. Preserved formatting and saved to main.txt.")

if __name__ == '__main__':
    main()
