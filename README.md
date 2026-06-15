# House Price Prediction

A Machine Learning project that predicts house prices based on various house features. The project includes data analysis, model training, and a web application for making predictions.

---

## Project Overview

This project uses Machine Learning techniques to estimate house prices. The model is trained on historical housing data and can predict prices based on user-provided inputs.

The project consists of:

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Model training and evaluation
- Model serialization using Pickle
- Flask-based web application

---

## Features

- House price prediction using Machine Learning
- Exploratory Data Analysis (EDA)
- Model training and evaluation
- Trained model saved as `.pkl`
- User-friendly web interface
- Real-time predictions

---

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Flask
- Pickle
- HTML
- CSS

---

## Project Structure

```text
HousePricePrediction/
│
├── data/
│   └── house_prices.csv
│
├── models/
│   └── house_price_model.pkl
│
├── nv/
│
├── app.py
├── eda.py
├── train_model.py
├── requirements.txt
└── README.md
```

---

## File Description

### data/house_prices.csv
Dataset used for training and testing the machine learning model.

### models/house_price_model.pkl
Serialized trained machine learning model.

### app.py
Main Flask application used to serve the prediction interface.

### eda.py
Script used for Exploratory Data Analysis and data visualization.

### train_model.py
Script responsible for training, evaluating, and saving the model.

### requirements.txt
Contains all required Python dependencies.

### README.md
Project documentation.

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/house-price-prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd house-price-prediction
```

### 3. Create Virtual Environment

```bash
python -m venv nv
```

### 4. Activate Virtual Environment

Windows:

```bash
nv\Scripts\activate
```

Linux/Mac:

```bash
source nv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

Start the Flask application:

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## Machine Learning Workflow

1. Load Dataset
2. Clean Data
3. Perform Exploratory Data Analysis
4. Feature Engineering
5. Train Machine Learning Model
6. Evaluate Performance
7. Save Model using Pickle
8. Deploy with Flask

---

## Model Performance

Current Results:

- Train R² Score: 0.9144
- Test R² Score: 0.2638
- MAE: 2439.80
- RMSE: 38166.39

---

## Future Improvements

- Improve model accuracy
- Reduce overfitting
- Add more features
- Hyperparameter tuning
- Deploy on AWS
- Add interactive charts and visualizations

---

## Screenshots

Add screenshots of your application here.

Example:

```text
screenshots/homepage.png
screenshots/prediction.png
```

---

## Requirements

Generate requirements file using:

```bash
pip freeze > requirements.txt
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Author

Naveen Singh

B.Tech Student

Machine Learning & AWS Enthusiast

---

## License

This project is for educational and learning purposes.