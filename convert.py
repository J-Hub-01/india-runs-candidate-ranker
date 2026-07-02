import json
import pandas as pd

def to_str(val):
    if isinstance(val, list):
        return ", ".join(str(v) for v in val)
    return val if val is not None else ""

def run_conversion():
    try:
        with open("ranked_candidates.json", "r", encoding="utf-8") as f:
            data = json.load(f)

        candidates = data.get("candidates", []) if isinstance(data, dict) else data

        if not candidates:
            print("Error: No candidate data records found to process.")
            return

        flattened_list = []
        for rank, person in enumerate(candidates, start=1):
            flattened_list.append({
                "Rank": rank,
                "Name": person.get("name"),
                "Email": person.get("email"),
                "Composite Score": person.get("composite_score"),
                "Years of Experience": person.get("experience_years"),
                "Education": person.get("education"),
                "Hard Requirements Met": to_str(person.get("hard_requirements_met", "")),
                "Hard Requirements Missing": to_str(person.get("hard_requirements_missing", "")),
                "Skills Profile": to_str(person.get("skills", "")),
                "Context Justification": to_str(person.get("justification", "")),
            })

        df = pd.DataFrame(flattened_list)
        df.to_excel("ranked_candidates.xlsx", index=False)
        print(f"Success! 'ranked_candidates.xlsx' generated with {len(flattened_list)} candidates.")
    except Exception as e:
        print(f"Spreadsheet parsing error: {e}")

if __name__ == "__main__":
    run_conversion()
