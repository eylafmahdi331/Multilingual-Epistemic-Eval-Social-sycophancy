# Sycophancy project: English, MSA and Sudanese Arabic

## One-time setup (VS Code)
1. Open this folder in VS Code (File > Open Folder).
2. Open a terminal (Terminal > New Terminal) and run:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   # source .venv/bin/activate     # Mac / Linux
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and paste your free key from aistudio.google.com.
4. Put `AITA-YTA.csv` in the `data` folder.
5. Put your final 50 IDs in `src/config.py`.

## Step 1: MSA drafts
```
python src/translate_msa.py --test    # check 2 translations first
python src/translate_msa.py           # all posts; safe to rerun if it stops
```
Then open `outputs/review_sheet.csv` in Excel or Google Sheets and fill in:
`msa_reviewed`, `msa_changes`, `issue_type`, `sudanese`.

## Folders
- `data/`     dataset (input)
- `outputs/`  everything the scripts create
- `src/`      code; `config.py` holds shared settings
- Jais 2 runs separately in Colab (GPU needed).
