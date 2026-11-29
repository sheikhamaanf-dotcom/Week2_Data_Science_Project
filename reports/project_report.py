import os
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import Image


# Create Reports folder if not available
os.makedirs("Reports", exist_ok=True)

# PDF file path
pdf_path = "Reports/Week2_Data_Science_Project_Report.pdf"

doc = SimpleDocTemplate(
    pdf_path,
    pagesize=A4,
    rightMargin=40,
    leftMargin=40,
    topMargin=40,
    bottomMargin=40
)

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "TitleCustom",
    parent=styles["Title"],
    fontSize=22,
    leading=28,
    alignment=1,
    textColor=colors.darkblue
)

heading_style = ParagraphStyle(
    "HeadingCustom",
    parent=styles["Heading2"],
    textColor=colors.darkblue,
    spaceBefore=15,
    spaceAfter=8
)

story = []

# Title
story.append(Spacer(1, 1.5 * inch))
story.append(Paragraph("RETAIL SALES ANALYSIS & PREDICTION", title_style))
story.append(Spacer(1, 15))
story.append(Paragraph(
    "Week 2 - Data Science Internship Project",
    styles["Heading2"]
))
story.append(Spacer(1, 20))
story.append(Paragraph("Organization: WeIntern Pvt. Ltd.", styles["Normal"]))
story.append(Paragraph("Domain: Data Science", styles["Normal"]))
story.append(Paragraph("Prepared by: Data Science Intern", styles["Normal"]))
story.append(PageBreak())

# 1 Introduction
story.append(Paragraph("1. Introduction", heading_style))
story.append(Paragraph(
    "This project focuses on retail sales data analysis and sales prediction. "
    "Python libraries and machine learning techniques were used to clean, "
    "process, analyse and model the retail sales dataset.",
    styles["BodyText"]
))

# 2 Objective
story.append(Paragraph("2. Project Objectives", heading_style))
story.append(Paragraph(
    "• Clean and preprocess retail sales data.<br/>"
    "• Handle missing values and duplicate records.<br/>"
    "• Perform exploratory data analysis (EDA).<br/>"
    "• Visualize sales patterns using graphs.<br/>"
    "• Build and evaluate machine learning regression models.",
    styles["BodyText"]
))

# 3 Dataset
story.append(Paragraph("3. Dataset Description", heading_style))
story.append(Paragraph(
    "The original dataset contained 253 rows and 8 columns. "
    "It included Order ID, Order Date, Product Name, City, Quantity, "
    "Unit Price, Sales Amount and Payment Mode.",
    styles["BodyText"]
))

# 4 Data Cleaning
story.append(Paragraph("4. Data Cleaning and Preprocessing", heading_style))
story.append(Paragraph(
    "The dataset was cleaned by handling missing values, removing duplicate "
    "records, standardizing categorical values and handling an extreme "
    "outlier in Sales Amount. Categorical variables were encoded using "
    "one-hot encoding.",
    styles["BodyText"]
))
story.append(Paragraph(
    "Final cleaned dataset: 250 rows and 21 columns. "
    "No missing values remained in the final dataset.",
    styles["BodyText"]
))

# 5 EDA
story.append(Paragraph("5. Exploratory Data Analysis", heading_style))
story.append(Paragraph(
    "Exploratory Data Analysis was performed to understand the retail sales "
    "dataset. Product-wise sales analysis, monthly sales analysis and "
    "correlation analysis were carried out. Graphs were created using "
    "Matplotlib and Seaborn.",
    styles["BodyText"]
))

# 6 Machine Learning
story.append(Paragraph("6. Machine Learning Models", heading_style))
story.append(Paragraph(
    "Three regression approaches were evaluated:<br/>"
    "1. Linear Regression<br/>"
    "2. Ridge Regression with hyperparameter tuning<br/>"
    "3. Random Forest Regressor",
    styles["BodyText"]
))
story.append(Paragraph(
    "The dataset was divided into 80% training data and 20% testing data.",
    styles["BodyText"]
))

# 7 Model Evaluation
story.append(Paragraph("7. Model Evaluation Results", heading_style))

data = [
    ["Model", "MAE", "RMSE", "R² Score"],
    ["Linear Regression", "12479.89", "15563.11", "-0.0997"],
    ["Ridge Regression", "12408.28", "15429.30", "-0.0809"],
    ["Random Forest", "12855.16", "15984.18", "-0.1600"]
]

table = Table(data, colWidths=[130, 90, 90, 80])
table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
    ("PADDING", (0, 0), (-1, -1), 8)
]))

story.append(table)

# 8 Feature Importance
story.append(Paragraph("8. Feature Importance", heading_style))
story.append(Paragraph(
    "Random Forest feature importance analysis indicated that Unit Price "
    "and Quantity were among the most influential features in the trained "
    "model. These scores represent relative model importance and do not "
    "establish causal relationships.",
    styles["BodyText"]
))

# 9 Conclusion
story.append(Paragraph("9. Conclusion", heading_style))
story.append(Paragraph(
    "The project successfully completed data cleaning, preprocessing, "
    "exploratory analysis, visualization and regression model evaluation. "
    "Among the evaluated models, Ridge Regression produced the lowest MAE "
    "and RMSE and the highest R² score. However, all models had negative "
    "R² scores, indicating that their predictive performance was poor on "
    "the test data. Further improvements may require more data and better "
    "features.",
    styles["BodyText"]
))

# 10 Tools
story.append(Paragraph("10. Tools and Technologies Used", heading_style))
story.append(Paragraph(
    "Python, Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn.",
    styles["BodyText"]
))

# 11. Graphs and Visualizations

story.append(PageBreak())
story.append(Paragraph("11. Graphs and Visualizations", heading_style))

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

graph_files = [
    ("Correlation Heatmap", "correlation_heatmap.png"),
    ("Monthly Sales Analysis", "monthly_sales_analysis.png"),
    ("Payment Mode Analysis", "payment_mode_analysis.png"),
    ("Sales by City", "sales_by_city.png"),
    ("Sales by Product", "sales_by_product.png"),
    ("Ridge Prediction Graph", os.path.join("graphs", "ridge_prediction_graph.png"))
]

for title, filename in graph_files:

    graph_path = os.path.join(project_dir, filename)

    if os.path.exists(graph_path):
        story.append(Paragraph(title, heading_style))
        story.append(Image(graph_path, width=450, height=260))
        story.append(Spacer(1, 15))
    else:
        print("Graph not found:", graph_path)

# Generate PDF
doc.build(story)

print("Professional Project Report Generated Successfully!")
print("PDF Location:", pdf_path)