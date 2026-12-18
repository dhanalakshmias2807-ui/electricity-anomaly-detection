# Identifying Abnormal Electricity Patterns in Companies

A data science and machine learning project that finds **unusual electricity use** in a real steel company,
using Python, statistics and an **Isolation Forest** model. Made as an A3 poster for my BTech AIML course.

![Poster](Electricity_Anomaly_Poster_A3.png)

## Dataset
**Steel Industry Energy Consumption** – UCI Machine Learning Repository (id 851).
One reading every 15 minutes from a steel company in South Korea, 1 Jan – 31 Dec 2018 (35,040 rows, 11 columns, no missing values).
Source: https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption (licence: CC BY 4.0).
A copy is included here as `Steel_industry_data.csv`.

## Method
1. Load and clean the data with Pandas (dates, hour of day, weekend)
2. Find the normal daily pattern (weekday vs weekend)
3. Flag abnormal **days** with a robust z-score (> 3)
4. Flag abnormal **15-minute readings** with Isolation Forest (scikit-learn, 7 features, 1% contamination)
5. Visualise the results with Matplotlib

## Results
- Normal pattern: weekdays run from about 8:30 am to 9 pm with a lunch break at 12–1 pm; weekends use much less.
- **26 abnormal days**: very high use in Jan–Feb, very low use on holidays (New Year, Lunar New Year, Chuseok, Christmas).
- **351 abnormal readings (1%)**: high use at midnight–5 am, power used during the lunch break, and jumps at start-up time.
- January has the most abnormal readings (66); about half (178) happen on weekends.

## Files
| File | What it is |
|---|---|
| `Electricity_Anomaly_Detection.ipynb` | Jupyter notebook with all the code and graphs |
| `electricity_anomaly.py` | The same code as a Python script |
| `Steel_industry_data.csv` | The dataset |
| `e1_daily.png` … `e4_months.png` | The 4 graphs |
| `Electricity_Anomaly_Poster_A3.pdf` / `.png` | The A3 poster |
| `electricity_poster.html` | Poster source (HTML/CSS) |

## How to run
**Jupyter:** keep the notebook and the CSV in the same folder, open the notebook and click *Run All*.
**Google Colab:** upload the notebook, upload `Steel_industry_data.csv` with the folder icon, then *Runtime → Run all*.

Libraries: `pandas`, `numpy`, `matplotlib`, `scikit-learn`.

## Tools used
ChatGPT / Claude (AI help with code and content), UCI Repository, Python, Pandas, Matplotlib, scikit-learn, Jupyter Notebook.

---
Dhanalakshmi A S · 2nd Year BTech AIML · S-VYASA, Bengaluru
