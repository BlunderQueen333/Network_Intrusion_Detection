🛡️ ML-Powered Network Intrusion Detection System (NIDS)

An automated security tool designed to detect network anomalies and cyber threats (such as DoS and Probing attacks) using Machine Learning. This project utilizes a **Random Forest** classifier trained on the **NSL-KDD dataset** and is fully containerized using **Docker** for easy deployment.

🚀 Key Features
- High Accuracy: Utilizing a Random Forest algorithm to classify network traffic with high precision.
- Threat Detection: Specifically trained to identify:
  - DoS: Denial of Service attacks.
  - Probe:Surveillance and probing attacks.
- Scalable & Portable: Dockerized application ensures it runs consistently across different environments.
- Data Processing: Includes a preprocessing pipeline to handle categorical data and normalization.

🛠️ Tech Stack
- Language: Python 3.9+
- Machine Learning: Scikit-learn, Pandas, NumPy
- Containerization: Docker
- Dataset: NSL-KDD (Network Security Laboratory - Knowledge Discovery in Databases as from Kaggle.com)

---

💻 How to Run
```bash
# 1. Build the image
docker build -t nids-app .

# 2. Run the container
docker run -p 5000:5000 nids-app
