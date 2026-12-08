# Run the breast FNA labelling programme

1. Open a terminal at the project root. Put the images in `data/` beside `main/`, keeping their original subfolders.

2. Install the dependencies once.

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r main/requirements.txt
   ```

3. Start the programme and enter your name. At the saved-image prompt, press **Enter** to label unlabelled patches in your assigned batch. Then enter a diagnosis code (**C1**, **C2**, **C3**, **C4** or **C5**) to see only patches in that category, or press **Enter** to label across diagnoses. Batches go to Andreea, Seb, Ehsan and Olivia in that order. The programme randomises the patches and mixes diagnoses where possible.

   ```bash
   .venv/bin/python main/batch_features.py --windowed
   ```

4. Use **Colour** or **Black and white** at the top right to switch views. Click around a nucleus and press **Enter** to refine it. Press a key to accept the yellow outline or click to retrace. After accepting at least three nuclei, press **Enter** with no points selected to save the patch in `results/`. Press **Enter** again to advance.

5. To review saved outlines instead, enter an image number such as `3` or an inclusive range such as `3-5` at startup. Saved patches open in ascending image-number order. For your own patches, click **Edit outlines** to move, delete or add outlines. Press **Enter** to add each new outline, then click **Finish outline** and **Save changes**.

6. Each teammate gets their own CSV and outline database, such as `results/Andreea.csv` and `results/Andreea_nucleus_outlines.sqlite3`. The CSV stores one row per finished image with its `C1`–`C5` diagnosis label. The database stores the exact points so you can recalculate features later. PNG previews are generated in `results/saved_outlines/`.

7. If you change a feature formula, run this command to update the team CSVs using the saved outlines.

   ```bash
   .venv/bin/python main/batch_features.py --recalculate
   ```

8. To share your labelling work, stage only your CSV and database. For example, Andreea runs:

   ```bash
   git add -- results/Andreea.csv results/Andreea_nucleus_outlines.sqlite3
   ```

   Commit and push those two files. The programme can regenerate PNG previews from the shared results.

The programme refreshes `results/combined.csv` when it starts and after saving labels, editing outlines, or recalculating features. To also pick up changes made outside the programme, such as after a Git pull, keep this command running in a separate terminal.

```bash
.venv/bin/python main/batch_features.py --watch-csvs
```
