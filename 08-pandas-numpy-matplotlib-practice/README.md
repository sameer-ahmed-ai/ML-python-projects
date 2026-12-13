# 08 — Pandas, NumPy and Matplotlib Practice

Practice tasks covering Pandas DataFrames and Series, a NumPy marks
array, and Matplotlib charts. Each question is a separate, runnable
Python file.

## Files

| File | What it does |
| --- | --- |
| `question_01_pandas_basics.py` | Creates a student DataFrame; shows the full data, first 3 rows, Name + Marks columns, Ahmed's marks, and average / highest / lowest marks. |
| `question_02_pandas_filtering.py` | Filters students by marks (> 80, < 70), AI department, and CS students with marks > 80. |
| `question_03_pandas_status_column.py` | Adds a Pass/Fail `Status` column and a `Marks_Percentage` column. |
| `question_04_pandas_sorting.py` | Sorts students by marks (ascending and descending), age, and department. |
| `question_05_pandas_missing_values.py` | Detects missing marks with `isnull()`, then fills them with 0 and with the average marks. |
| `question_06_pandas_groupby.py` | Groups students by department: count, average marks, and highest marks per department. |
| `pandas_data_txt_students.py` | Reads student records from `DATA.txt` (in this folder) and prints the data with summary statistics. |
| `DATA.txt` | Sample student data (Name, Age, Department, Marks) used by `pandas_data_txt_students.py`. |
| `numpy_student_marks_array.py` | An 8×5 NumPy marks array: row sums, shape, size, mean / min / max, and boolean filtering. |
| `pandas_series_marks_practice.py` | Pandas Series practice: arithmetic, statistics, comparison, filtering, sorting, unique values, value counts, and filling missing values. |
| `matplotlib_question_01_department_line_chart.py` | Line chart of students enrolled in each department, with values labelled on the points. |
| `matplotlib_question_02_midterm_final_bar_chart.py` | Grouped bar chart comparing midterm and final marks. |
| `matplotlib_question_03_working_hours_histogram.py` | Histogram of weekly working hours. |
| `matplotlib_languages_bar_chart.py` | Bar chart of votes for Computer Science, Software Engineering, Artificial Intelligence, Cyber Security, and Data Science. |

## How to Run

Install the required libraries:

```bash
pip install pandas numpy matplotlib
```

Then run any file from this folder, for example:

```bash
python question_01_pandas_basics.py
python pandas_data_txt_students.py
python matplotlib_question_02_midterm_final_bar_chart.py
```

Notes:

- No user input is needed; every script runs on its own.
- `pandas_data_txt_students.py` loads `DATA.txt` from the same folder
  as the script, so keep the two files together.
- The Matplotlib scripts open a chart window with `plt.show()`.
