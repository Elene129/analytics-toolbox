"""Short, offline course guides. Examples never describe uploaded results."""

import streamlit as st


GUIDES = {
    "data_ai": {
        "purpose": "Choose an analysis that answers a business question. Start by identifying what one row represents, what each field measures, and the decision you want to support.",
        "idea": "Descriptive analytics summarizes what happened; predictive analytics estimates an unknown outcome; prescriptive analytics compares actions and their consequences. Follow Data Overview → Churn Explorer or regression → Retention Decision. Numeric outcomes use linear regression; binary outcomes use logistic regression.",
        "formulas": [],
        "example": "A subscription business first describes cancellations by contract, then estimates cancellation probability, then compares the costs of contacting customers versus missing customers who leave. These are three different questions using the same dataset.",
        "interpretation": "Start in Data Overview to inspect the preview and quality. Every analysis has local AI controls to explain its results or propose a business action; regression tabs also compare eligible models. Finish in AI Overview & Recommendations for a summary across completed work, one next analysis, or a business pilot. Results retain their own filters, populations, and evaluation cohorts; separate comments are not customer-linked. Business proposals are hypotheses to test, with Action, Evidence, Measure, and Missing information. Ask about these results supports short follow-ups using the current aggregates and up to two recent exchanges from that panel. Never paste customer data or keys; only Send makes a chat request. Calculations need no API key; only an explicit AI button click reads the server's key and sends a request.",
        "limits": "An uploaded file may omit important customers, contain errors, or include information unavailable at prediction time. Agree on the outcome, time period, and business costs before interpreting a result. A model supports a decision; it does not establish that an action causes an improvement.",
    },
    "overview": {
        "purpose": "Understand the structure, quality, and distributions of a dataset before choosing a model. A population is the full group of interest; a sample is a subset. Your upload may be either, depending on collection.",
        "idea": "The mean is the arithmetic average; the median is the middle of sorted values. Quartiles mark the 25th, 50th, and 75th percentiles. Standard deviation measures spread in original units; this overview uses sample SD with n−1. Missing counts include nulls and whitespace-only cells; duplicates count repeated rows beyond the first occurrence.",
        "formulas": [r"\bar{x}=\frac{\sum_i x_i}{n},\qquad s=\sqrt{\frac{\sum_i(x_i-\bar{x})^2}{n-1}}"],
        "example": "For values 10, 10, and 100, the mean is 40 and the median is 10. The extreme value pulls the mean upward. If 2 of 10 cells are missing, the missing percentage is 20%.",
        "interpretation": "Use bars for category counts or percentages, histograms for numeric distributions, box plots for grouped spread, and scatterplots for two numeric fields. Pearson correlation describes linear association from −1 to +1; outliers can change it substantially.",
        "limits": "SD needs at least two observations. A missing value is not automatically zero; a duplicate is not automatically an error. Association does not establish causation, and a sample may not represent the intended population.",
    },
    "churn": {
        "purpose": "Locate groups with high churn risk and groups contributing many departures. A high rate and a large churn count answer different business questions.",
        "idea": "For group g, C is the churn count and V is the count of valid binary outcomes. Group size includes all rows, but rates exclude missing or invalid outcomes. The overall reference rate uses the current filters. Percentage-point differences subtract rates, rather than calculate percentage growth.",
        "formulas": [r"r_g=\frac{C_g}{V_g},\qquad \Delta_g\ (\mathrm{pp})=100(r_g-r_{\mathrm{overall}})",
                     r"\chi^2=\sum_{i,j}\frac{(O_{ij}-E_{ij})^2}{E_{ij}},\qquad E_{ij}=\frac{(\mathrm{row\ total})(\mathrm{column\ total})}{N}"],
        "example": "Group A has 10 departures, 30 nondepartures, and 2 blank outcomes: its rate is 10/40 = 25%, with 42 total customers. Group B has 15 departures among 100 valid customers: more departures, but a lower 15% rate. If the filtered overall rate is 20%, A is +5 percentage points above it.",
        "interpretation": "The chi-square null hypothesis is independence; the alternative is association. Degrees of freedom equal (rows−1)(columns−1). A p-value measures how incompatible the observed table is with independence, assuming the test conditions hold; it is not the probability that the null is true.",
        "limits": "Independent observations are assumed. Expected counts below five weaken the approximation. Missing groups are shown separately but excluded from the test. Small-group rates can be unstable; statistical association does not prove a cause.",
    },
    "linear": {
        "purpose": "Predict a numeric outcome with one predictor (simple regression) or several (multiple regression). OLS chooses coefficients to minimize training squared errors.",
        "idea": "An intercept is the prediction at numeric zero and reference categories. A slope describes a one-unit change, holding other inputs fixed. A k-level category uses k−1 dummy coefficients; an interaction allows one effect to depend on another. Complexity counts all coefficients, including the intercept.",
        "formulas": [r"\hat y=\beta_0+\beta_1x_1+\beta_2x_2+\beta_{12}x_1x_2",
                     r"\mathrm{MSE}_{train}=\frac{\sum_{train}(y-\hat y)^2}{n_{train}},\qquad\mathrm{MSPE}_{test}=\frac{\sum_{test}(y-\hat y)^2}{n_{test}}",
                     r"\begin{aligned}\mathrm{Test}\ R^2&=1-\frac{\sum_{test}(y-\hat y)^2}{\sum_{test}(y-\bar y_{test})^2}\\\mathrm{MSPE\ reduction}\ (\%)&=100\left(1-\frac{\mathrm{model\ MSPE}}{\mathrm{baseline\ MSPE}}\right)\end{aligned}"],
        "example": "For the illustrative equation predicted charge = 20 + 2 × tenure + 5 × category indicator, tenure 3 and indicator 1 produce 31. The indicator's reference category is 0. This is not a fitted Telco equation.",
        "interpretation": "Residuals are actual minus fitted values; curves suggest missed structure and widening spread suggests changing variance. Training R² = 1−SSE/SST compares residual with total squared variation; adjusted R² accounts for complexity. Standard errors, t-tests, and 95% intervals address coefficient uncertainty; the F-test checks all slopes jointly. RMSE is √MSPE in original units. Test R² can be negative. The usable baseline predicts the training mean. Compare identical rows and splits: extra terms may lower training error while raising test error.",
        "limits": "Classical inference assumes suitable linear form, independent errors, and constant variance; normal errors support exact small-sample tests. Constant test outcomes make test R² undefined; zero baseline MSPE makes percentage reduction undefined. Repeated model selection on test results requires separate final validation.",
    },
    "logistic": {
        "purpose": "Estimate the probability of a binary outcome, such as Churn = Yes. The selected positive class is coded 1; the other class is 0.",
        "idea": "Logistic regression models log-odds as a linear equation and uses the sigmoid to keep probabilities between 0 and 1. Maximum likelihood chooses coefficients making the observed training labels most likely. The current fit is unpenalized. Numeric slopes use original units; categorical effects compare with a displayed reference category.",
        "formulas": [r"z=\log\frac{p}{1-p}=\beta_0+\sum_j\beta_jx_j,\qquad p=\frac{1}{1+e^{-z}}",
                     r"\mathrm{Odds\ ratio}=e^{\beta_j},\qquad \%\mathrm{\ change\ in\ odds}=100(e^{\beta_j}-1)"],
        "example": "A coefficient of approximately 0.693 doubles the odds, holding other inputs fixed. Starting from probability 20% (odds 0.25), doubled odds are 0.5, corresponding to probability 33.3%—not a 100-percentage-point probability increase.",
        "interpretation": "A positive coefficient increases log-odds of the selected class; an odds ratio below 1 reduces odds. Residual deviance measures lack of fit. AIC = −2 log-likelihood + 2k and BIC = −2 log-likelihood + k log(n) balance fit and parameter count. Compare them only for the same outcome and training rows. A cutoff converts probabilities into labels in Confusion Matrix.",
        "limits": "Predictors must be known before the outcome; IDs and outcome-revealing fields are excluded. Imputation, scaling, and category references use training rows. Separation, redundancy, dependence, or an unsuitable log-odds specification can undermine estimation or interpretation; prediction is not causation.",
    },
    "confusion": {
        "purpose": "Check a fitted classifier against held-out actual outcomes and explore the business consequences of changing its cutoff. First click Fit logistic regression in the Logistic Regression tab. App restarts clear the fitted model from session memory, so fit it again afterward.",
        "idea": "TP means a correctly flagged positive; TN a correctly unflagged negative; FP a false alarm; FN a missed positive. Positive means the selected outcome class. Rates use different denominators, so precision and recall answer different questions.",
        "formulas": [r"\begin{aligned}\mathrm{Accuracy}&=\frac{TP+TN}{N},\quad\mathrm{Precision}=\frac{TP}{TP+FP}\\\mathrm{Recall}&=\mathrm{TPR}=\frac{TP}{TP+FN}\end{aligned}",
                     r"\mathrm{TNR}=\frac{TN}{TN+FP},\quad\mathrm{FPR}=\frac{FP}{TN+FP},\quad\mathrm{FNR}=\frac{FN}{FN+TP}",
                     r"\mathrm{Cost}=FP\,c_{FP}+FN\,c_{FN}"],
        "example": "With TN=50, FP=10, FN=5, and TP=35, there are 100 test customers: accuracy is 85%, precision 77.8%, and recall 87.5%. At example costs of 1 per false alarm and 5 per miss, total cost is 10×1 + 5×5 = 35.",
        "interpretation": "Misclassification is (FP+FN)/N. TN+FP rates and FN+TP rates each sum to 100% within actual class. Lowering the cutoff flags more customers, trading misses for false alarms. ROC plots TPR against FPR; AUC measures ranking ability across cutoffs, not probability calibration: 0.5 is random ranking and 1 is perfect ranking. Cutoff changes reuse the same model and probabilities.",
        "limits": "Accuracy can hide poor minority-class recall. Zero denominators produce N/A. Costs are editable assumptions, not measured savings. The test cost curve is retrospective; choose policies on separate validation data before final test evaluation.",
    },
    "segments": {
        "purpose": "Find similar numeric customer profiles without using churn as an input, then describe segment sizes, typical values, and observed churn rates afterward.",
        "idea": "K-means assigns profiles to centroids and minimizes within-cluster sum of squares. Missing numeric values use medians; features use mean-zero, unit-variance scaling with population SD so large-unit features do not dominate. Centroids summarize profiles; segment numbers are labels, not ranks.",
        "formulas": [r"z_j=\frac{x_j-\bar{x}_j}{s_j},\qquad\mathrm{WCSS}=\sum_{c=1}^{k}\sum_{i\in c}\lVert z_i-\mu_c\rVert^2",
                     r"J(A,B)=\frac{|A\cap B|}{|A\cup B|}"],
        "example": "For already standardized profiles (0,0) and (3,4), Euclidean distance is 5 and Manhattan distance is 7. Service sets {internet, phone} and {internet, TV} have Jaccard similarity 1/3.",
        "interpretation": "The elbow chart shows diminishing WCSS improvements as clusters increase. Euclidean uses straight-line distance; Manhattan sums absolute differences. Cosine compares direction using scale-normalized, uncentered vectors here; Jaccard compares service sets. Smaller distances or larger similarities indicate closer profiles. Content-based suggestions use profile similarity; the optional collaborative example recommends unseen items used by people sharing at least one item with the selected user.",
        "limits": "K-means favors compact clusters and is sensitive to outliers, scaling, and chosen features. An elbow is a judgment aid, not proof of an optimal k. Similarity is not evidence that a recommendation will work. Collaborative suggestions require user-item data; zero vectors or empty service sets can make similarity undefined.",
    },
    "text": {
        "purpose": "Summarize comments using term frequencies, review length, and local English sentiment scores. Upload comments separately or explore the clearly labeled synthetic examples, which are not Telco customer records.",
        "idea": "Tokenization splits text into units. Frequency analysis lowercases text, excludes English stop words and one-character tokens, and counts words and adjacent pairs in the cleaned token sequence. A document-term matrix stores counts by document and term. The vocabulary is capped at 2,000 words/bigrams; its preview shows up to 20 comments and 25 terms. Review-length word counts include stop words from the original text.",
        "formulas": [r"\mathrm{DTM}_{ij}=\mathrm{count\ of\ term}\ j\ \mathrm{in\ comment}\ i"],
        "example": "The cleaned tokens 'service service fast' give service=2 and fast=1 in a document-term row. A hypothetical VADER compound score of +0.60 is labeled positive, −0.20 negative, and 0.00 neutral; these are illustrative scores, not scores calculated for that phrase.",
        "interpretation": "VADER scores the original text, retaining punctuation, capitalization, and negation cues. Compound scores range from −1 to +1: at least +0.05 is positive, at most −0.05 negative, and otherwise neutral. Bar charts summarize these labels; rating box plots compare sentiment or length by numeric rating.",
        "limits": "Blank comments are excluded. Frequency is not importance or sentiment. VADER can miss sarcasm, domain language, context, and multilingual meaning. Ratings may disagree with text scores; inspect the comments before drawing business conclusions.",
    },
}


def render_theory(topic: str) -> None:
    guide = GUIDES[topic]
    with st.expander("Theory & interpretation", expanded=False):
        st.markdown("**Purpose**")
        st.write(guide["purpose"])
        st.markdown("**Key idea and formula**")
        st.write(guide["idea"])
        for formula in guide["formulas"]:
            st.latex(formula)
        st.markdown("**Illustrative example · not your uploaded results**")
        st.write(guide["example"])
        st.markdown("**How to read results**")
        st.write(guide["interpretation"])
        st.markdown("**Assumptions and limits**")
        st.write(guide["limits"])
