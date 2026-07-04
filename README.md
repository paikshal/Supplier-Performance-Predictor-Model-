# 🏭 AI-Driven Supplier Performance & Cost Optimization System

## 👤 Executive Summary (Resume-Style Description)
**Objective:** Developed an end-to-end Machine Learning pipeline to predict supplier performance (Good vs. Bad) post-change management, with a core focus on minimizing operational risks and optimizing financial costs.
**Key Impact:** 
- Successfully identified critical, non-obvious business drivers (e.g., newer suppliers outperforming older ones; visit frequency having zero impact on quality).
- Deployed a cost-optimized Random Forest model that balances False Positives (missed deals) and False Negatives (bad suppliers).
- Projected an annual direct cost saving of **₹72,000+** (on a conservative 50 suppliers/month volume) compared to baseline operations.
**Technical Stack:** Python, Pandas, Scikit-Learn (Random Forest, Logistic Regression, Gradient Boosting), GridSearchCV, SHAP for explainability, Streamlit for UI.

---

## 📊 1. The Business Problem & Core Objective
In supply chain management, working with unreliable suppliers leads to massive operational bottlenecks and financial losses. The goal of this project was to leverage historical data (984 suppliers, 24+ features) to build a predictive system capable of identifying whether a supplier will perform exceptionally (**1**) or below expectations (**0**). 

However, this is not just a standard classification problem. It is deeply tied to business costs:
*   **False Negative (FN):** Approving a Bad Supplier. **Cost: ₹1,500** (₹1,000 direct payout + ₹500 operational friction).
*   **False Positive (FP):** Rejecting a Good Supplier. **Cost: ₹1,000** (Opportunity cost of a missed deal).

The overarching objective was to find the "sweet spot" that minimizes overall business cost while maintaining a healthy pipeline of reliable suppliers.

---

## 🔍 2. Data-Driven Insights & EDA (Observations)
Our Exploratory Data Analysis (EDA) shattered several existing business assumptions through rigorous statistical validation:

### A. The Baseline Imbalance
*   **Observation:** The dataset was highly imbalanced. 78.5% of suppliers were performing poorly, while only 21.4% were good.
*   **Decision:** Standard accuracy would be highly misleading. We prioritized **Recall** (catching bad suppliers) and used `class_weight='balanced'` in modeling to penalize minority class misclassifications.

### B. The "Age" Factor (`SupplierAssociationYears`)
*   **Observation:** There is a strong negative correlation (-0.44) between association years and performance. Newer suppliers (median 25 years) significantly outperformed legacy suppliers (median 43 years). 
*   **Business Insight:** *"Purane suppliers deteriorate karte hain over time."* The business needs to consistently onboard fresh vendors rather than blindly trusting legacy relationships.

### C. The Myth of "Visits" and "Appraisals"
*   **Observation:** Both the frequency of managerial visits (`Last3MVisit`, `Last6MVisit`, etc.) and the suppliers' Self-Appraisal scores (`Q1` to `Q6`) showed identical medians (Score = 5) across both Good and Bad performers.
*   **Business Insight:** Stop wasting resources on increasing visit frequencies. Furthermore, self-ratings are heavily biased and completely unreliable as a performance metric.

### D. Prestige vs. Value
*   **Observation:** `SupplierValueCategory` was the strongest categorical predictor (High Value = 31.6% success vs Low Value = 9.2%). Surprisingly, in terms of standard categories, "Tin" outperformed "Platinum". 
*   **Business Insight:** Actual internal value categorization matters far more than superficial prestige tags. Location F also emerged as the most reliable geographical hub (30.8% success).

### E. Financial Health
*   **Observation:** Good suppliers generally possess higher financial health scores. We identified 16 statistical "outliers" (scores 17-30); however, 14 out of 16 were top-tier performers.
*   **Decision:** Retained these values as genuine business indicators rather than capping/removing them.

---

## 🧹 3. Data Engineering & Cleansing
To ensure a robust predictive model, rigorous data cleaning was applied:
1.  **Missing Values & Imputations:** Handled missing locations, scaled incomes, and used group-wise median imputation for missing Appraisal scores.
2.  **Monotonicity & Logical Violations:** Cross-verified cumulative visit metrics. Ensured strict logical compliance (e.g., 3M Visits ≤ 6M Visits ≤ 12M Visits). Found and fixed 25 violations in the raw data.
3.  **Feature Encoding:** Mapped categorical features to numeric equivalents (e.g., listed status, distance, value categories) and generated dummy variables for locations.

---

## 🤖 4. Predictive Modeling & Hyperparameter Tuning
Three core algorithms were rigorously tested: Gradient Boosting, Logistic Regression, and Random Forest.

**Initial Results:**
*   **Random Forest** emerged as the winner due to its ability to handle non-linear relationships.
*   Initial tuning yielded an F1-Score of 0.7097 and a Cross-Validation AUC of 0.87.

**Hyperparameter Tuning (GridSearchCV):**
We ran 360 fits across 72 candidates to aggressively optimize for Recall. 
*   **Best Parameters:** `{'class_weight': 'balanced', 'max_depth': 5, 'min_samples_split': 5, 'n_estimators': 300}`
*   **Outcome:** The tuned model boosted the Recall from 78.5% to **90.4%**. It successfully caught 79% of the bad suppliers in the test holdout.

---

## 💰 5. Cost-Benefit Analysis & Business Validation
A model is only as good as the money it saves. We translated the confusion matrix directly into a financial Cost-Benefit Analysis to choose the optimal prediction threshold.

### Threshold Comparison (Based on Test Set)
| Threshold | Missed Bad (FN) | False Alarm (FP) | Total Cost (₹) | Amount Saved (₹) |
| :--- | :--- | :--- | :--- | :--- |
| 0.3 | 4 | 63 | 69,000 | 57,000 |
| **0.4** | **11** | **24** | **40,500** | **46,500** |
| 0.5 | 13 | 10 | 29,500 | 43,500 |
| 0.6 | 18 | 4 | 31,000 | 36,000 |

*   **Decision:** While mathematically a 0.5 threshold was the cheapest (₹29,500), the business required a balance: *"paisa bhi kam lage aur supplier bhi haath se na jaaye"* (minimize cost without losing too many potential deals). **Threshold 0.4** was selected as the optimal business sweet-spot.

### 📅 12-Month Future Simulation
Assuming a realistic volume of 50 suppliers evaluated per month:
*   **Without Model (Approve All):** Annual Loss of ₹198,000 (every bad supplier approved).
*   **With RF Model @ 0.4:** Total Cost Incurred is ₹126,000.
*   **Net Business Outcome:** **₹72,000 Net Annual Benefit** (Conservative estimate).

---

## 🔦 6. Proof of Concept: Model Explainability (SHAP)
To ensure the model isn't a "Black Box", we integrated SHAP (SHapley Additive exPlanations) to provide mathematical proof for predictions.

**Top Global Drivers:**
1.  **`SupplierAssociationYears` (0.148):** Extremely dominant. Higher values strictly push the prediction towards "Bad".
2.  **`SupplierValueCategory` (0.071):** High-value categorizations push predictions safely towards "Good".
3.  **`FinancialHealthScore` (0.035):** Strong financials correlate with reliable performance.

**Local Explanation Example (Supplier #78):**
*   **Actual:** Bad ❌ | **Predicted:** Bad ❌ (Probability: 84.5%)
*   **Why?** The SHAP mathematically proved that the supplier's high association years (+0.16 push towards Bad) and weak financial signals (+0.08 push towards Bad) completely outweighed their slightly decent self-appraisal score (-0.02 push towards Good).

---

## 🚀 Conclusion
This project successfully transitioned a qualitative, manual supplier evaluation process into a **quantifiable, data-driven, and financially optimized AI pipeline.** By debunking old myths (visits and self-appraisals) and focusing on true mathematical drivers (association years and financial health), the business is now equipped to save significant capital and drastically reduce supply chain risks.
