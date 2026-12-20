# InsightOpsAI
### AI-Powered Business Intelligence and Analytics System

InsightOpsAI is a web-based Business Intelligence and Analytics platform designed to help business owners understand business performance through interactive visualizations, machine learning-based sales forecasting, and AI-assisted business insights.

The system integrates business analytics, predictive modeling, and natural-language interaction into a single platform.

---

## Project Overview

Businesses generate large amounts of data from sales transactions, customer activities, payments, products, and delivery operations. Extracting meaningful insights from these datasets can be challenging without technical knowledge.

InsightOpsAI aims to simplify this process by providing an interactive dashboard and AI-assisted analytical capabilities.

## Key Features

- **Business Performance Dashboard:** Overview of important business metrics.
- **Sales and Revenue Analysis:** Monthly sales trends and revenue distribution.
- **Product Analytics:** Identification of top-performing products and categories.
- **Customer Analytics:** Customer behavior, spending patterns, and repeat customer analysis.
- **Seller Performance:** Analysis of seller-level business performance.
- **Delivery Analytics:** Delivery time and operational performance analysis.
- **Sales Forecasting:** Machine learning-based prediction using historical sales data.
- **AI-Assisted Chatbot:** Natural-language interaction for business-related questions.
- **Automated Business Insights:** AI-generated summaries and analytical observations.
- **CSV Export:** Export selected analytical data for further analysis.

## Technology Stack

### Frontend
- React
- JavaScript
- Axios
- Recharts
- Vite

### Backend
- Python
- FastAPI
- SQLite
- NumPy

### Artificial Intelligence and Machine Learning
- Scikit-learn
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- Gemini API

## System Architecture

The system follows a client-server architecture.

```text
User
 |
 v
React Frontend
 |
 | HTTP Requests (Axios)
 v
FastAPI Backend
 |
 +----------------------+
 |          |           |
 v          v           v
SQLite    Machine     Gemini API
Database  Learning    Integration
           Models
 |
 v
JSON Responses
 |
 v
Interactive Dashboard
```

## Machine Learning Models

The project evaluates multiple regression models for sales forecasting.

| Model | Purpose |
|---|---|
| Linear Regression | Baseline regression model |
| Random Forest | Ensemble-based prediction |
| Gradient Boosting | Sequential ensemble prediction |
| Naive Last-Value | Simple forecasting baseline |

Model performance is evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

## Project Structure

```text
InsightOpsAI/
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── backend/
│   ├── app.py
│   ├── routes.py
│   └── gemini_service.py
│
├── Notebooks/
│
├── .gitignore
├── README.md
└── requirements.txt
```

*Note: The directory structure may vary depending on the current project organization.*

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/insightops-ai.git
cd insightops-ai
```

### 2. Backend Setup

```bash
cd backend

python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure the required environment variables in a local `.env` file. Do not upload API keys or secrets to GitHub.

Start the backend (if `app.py` contains the FastAPI instance named `app`):

```bash
uvicorn app:app --reload
```

Backend default address:

`http://127.0.0.1:8000`

### 3. Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend default address:

`http://localhost:5173`

*Use the actual frontend and backend directory names and entry points if they differ.*

## Current Project Status

InsightOpsAI is an academic project prototype.

The system currently focuses on descriptive analytics, predictive sales analysis, and AI-assisted business interaction. Forecasting performance, AI reliability, security, and production deployment require further evaluation and improvement.

## Future Improvements

- Integration of Agentic AI workflows.
- Multi-agent business analysis.
- Improved sales forecasting performance.
- Retrieval-Augmented Generation (RAG).
- AI-generated business reports.
- Enhanced security and user authentication.
- Cloud deployment and scalability.

## Contributors

This project was developed by a team of three students.

1. [Member 1 Name]
2. [Member 2 Name]
3. [Member 3 Name]

## License

This project is intended for academic and educational purposes. Licensing and dataset redistribution terms should be confirmed before public reuse.
