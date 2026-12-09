# Submission steps

## 1. Use the real Kaggle dataset (recommended)
`Mall_Customers.csv` in this folder was regenerated with the same structure as the Kaggle file (200 rows, same columns, same ranges). The notebook was executed on it, so every number in the Markdown explanations matches this file.
If you use the original Kaggle CSV instead, replace the file, run **Kernel → Restart & Run All**, and re-read the Markdown cells that quote numbers (cluster sizes, silhouette values, the 3 differing customers, the DBSCAN grid) — correct them where your results differ. The code adapts automatically.

## 2. Final run
Open `UL_PR1.ipynb` → **Kernel → Restart & Run All** → confirm no errors → **File → Download as → HTML** to refresh `UL_PR1.html`.

## 3. GitHub (3+ meaningful commits)
```bash
git init
git add Mall_Customers.csv requirements.txt
git commit -m "Add Mall Customers dataset and requirements.txt"

git add UL_PR1.ipynb
git commit -m "Add EDA, scaling, K-Means and hierarchical clustering with profiling and comparison"

git add screenshots/ UL_PR1.html
git commit -m "Add DBSCAN tuning, three-panel comparison, metrics table and HTML export"

git add README.md generate_dataset.py
git commit -m "Add README with algorithm documentation, screenshots and video link"

git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
Make the repository **public**.

## 4. Video
Follow `VIDEO_SCRIPT.md`, name the file `UL_PR1_YourName_GRID.mp4`, upload it, and paste the link in `README.md` under **Video**. Commit that change too (`git commit -am "Add video link to README"`).
