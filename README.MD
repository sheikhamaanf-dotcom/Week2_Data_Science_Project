# Retail Sales Analysis and Prediction

## Project Overview
This project focuses on cleaning, preprocessing, analyzing, and predicting retail sales data using Python and Machine Learning techniques.

The objective is to understand retail sales patterns, explore customer purchasing behavior, and build regression models to predict sales amounts.

## Dataset Information
- Original records: 253
- Cleaned records: 250
- Original columns: 8
- Encoded columns: 21
- Missing values handled
- Duplicate records removed
- Outliers handled

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- ReportLab

## Project Workflow
1. Data Collection
2. Data Cleaning
3. Data Preprocessing
4. Exploratory Data Analysis (EDA)
5. Data Visualization
6. Feature Encoding
7. Machine Learning Model Building
8. Model Evaluation
9. Project Report Generation

## Machine Learning Models
The following regression models were implemented:

- Linear Regression
- Ridge Regression
- Random Forest Regression

### Model Evaluation
The models were evaluated using:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

Note: The models produced negative R² scores, indicating that their predictive performance was limited on this dataset. Ridge Regression performed comparatively better than the other tested models.

## Visualizations
The project includes visualizations for:
- Correlation Heatmap
- Monthly Sales Analysis
- Payment Mode Analysis
- Sales by City
- Sales by Product
- Ridge Regression Prediction

## Project Structure
```text
Week2_Data_Science_Project/
│
├── data/
│   ├── retail_sales_raw_dataset.csv
│   └── retail_sales_cleaned.csv
│
├── graphs/
│   └── ridge_prediction_graph.png
│
├── reports/
│   ├── Reports/
│   │   └── Week2_Data_Science_Project_Report.pdf
│   └── project_report.py
│
├── data cleaning.py
├── main.py
├── sales_prediction.py
├── correlation_heatmap.png
├── monthly_sales_analysis.png
├── payment_mode_analysis.png
├── sales_by_city.png
├── sales_by_product.png
└── README.md
```

## How to Run
1. Clone or download this repository.
2. Install the required Python libraries.
3. Open the project in PyCharm.
4. Run the Python scripts.

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn reportlab
```

## Project Outcome
This project provided practical experience in data cleaning, exploratory data analysis, visualization, and machine learning model evaluation.

## Author
Sheikh Amaan Sheikh Faiyyaz

Data Science Intern – WeIntern Pvt. Ltd.