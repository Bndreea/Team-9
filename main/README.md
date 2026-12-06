# Run the breast FNA labelling programme

1. Open a terminal at the project root. Put the images in `data/` beside `main/`, keeping their original subfolders.

2. Install the dependencies once.

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install -r main/requirements.txt
   ```

3. Start the programme. Enter your name and an inclusive image range, such as `6-25`.

   ```bash
   .venv/bin/python main/batch_features.py --windowed
   ```

4. Click around a nucleus and press **Enter** to refine it. Press a key to accept the yellow outline or click to retrace. After accepting at least three nuclei, press **Enter** with no points selected to save the patch in `results/`. Press **Enter** again to advance.

5. To edit a saved patch, include it in your range and click **Edit outlines**. You can drag points, select and delete an outline, or add outlines. Press **Enter** to add each new outline, then click **Finish outline** and **Save changes**.

6. Each teammate's measurements go into their own CSV, such as `results/Andreea.csv`, with one row per finished image. The `Diagnosis` column holds the dataset's `C1`–`C5` patch label. The programme stores the accepted outline coordinates in `results/nucleus_outlines.sqlite3` and saves a PNG preview in `results/saved_outlines/`. Saving the coordinates lets you reuse the same outlines when a feature formula changes.

7. If you change a feature formula, run this command to update the team CSVs using the saved outlines.

   ```bash
   .venv/bin/python main/batch_features.py --recalculate
   ```
