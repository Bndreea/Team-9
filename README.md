# DSS PROJECT LAB: Team 9- performing external validation on a basic ML model and trying to improve it so that it can be used in real-life applications 

## Stucture of repository
1. ml_models \
1.1 Group9 - built the initial machine learning models trained on the Wisconsin dataset \
1.2 external_validation - used the logistic regression model to predict malignancy of cells extracted from the Jain et al. dataset 

2. labeling \
2.1 main - contains the code for the labeling programme. The programme allows the user to outline a cell nuclei and then automatically calculates the feartures and saves the results in "/results" \
2.2 data - contains the "patches.zip" folder from the Jain et al. dataset (https://zenodo.org/records/20762698?googsrc=ai-uk)
2.3 results - stores the results obtained from the labeling programme. It contains the CSV file with the tabular features and SQlite file which stores all of the nuclei outlines from the labeled images 

Resources:
-paper containing the new dataset: https://arxiv.org/abs/2606.30209 \
-original dataset: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data \
-paper containing feature extraction algorithm:
- https://www.semanticscholar.org/paper/Nuclear-feature-extraction-for-breast-tumor-Street-Wolberg/53f0fbb425bc14468eb3bf96b2e1d41ba8087f36 
- https://www.google.com/url?sa=t&source=web&rct=j&opi=89978449&url=https://www.researchgate.net/publication/268356328_Cancer_Diagnosis_And_Prognosis_Via_Linear-Programming-Based_Machine_Learning/download&ved=2ahUKEwjl2ZrStMSYAxVtX0EAHVSJDQkQFnoECB8QAQ&usg=AOvVaw0HYH8_hK4nom-X8rQcifZp