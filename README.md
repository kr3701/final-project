# Final Project Write Up
## 1. Introduction
New York City's Urban Park Rangers respond to calls about animals in parks across all five boroughs, from healthy wildlife that needs to be left alone to animals that are injured on arrival. Rangers have limited time and staff, so knowing which calls are most likely to involve an animal in serious trouble could help decide which calls need the fastest response. My research question is: using only information available when a call comes in, can it be determined whether the animal will turn out to be urgent? Urgent will be defined as if the ranger recorded the animal's condition as "Injured" or "DOA" (dead on arrival). Not urgent is defined as if the condition was "Healthy" or "Unhealthy". This question makes the task at hand a binary classification problem. The dataset used was from NYC Open Data and it was called "NYC Urban Park Ranger Animal Condition Response dataset" which has 9,464 calls recorded from 2018 to 2026 [https://data.cityofnewyork.us/Environment/Urban-Park-Ranger-Animal-Condition-Response/fuhs-xmg2/about_data](url). After removing calls which no recoded animal condition, 8,407 calls remain and 40.4% of them are urgent. That means a model that always guesses "not urgent" would be right 59.6% of the time so they were excluded. The models use only the animal class, species, species status, call source, borough, the year, month, and hour of the call, and the number of animals reported. A baseline, logistic regression, and a random forest are compared as well as testing whether adding species-name embeddings from a pre-trained Hugging Face model (sentence-transformers `all-MiniLM-L6-v2`) improves predictions. The model beat the baseline modestly, reaching about 71% accuracy and an ROC AUC of about 0.77, and the embeddings add little. 

In summary, the models beat the 59.6% baseline accuracy only modestly: the best model--a random forest-- reaches about 71% accuracy and an ROC AUC of about 0.77, while catching roughly 60% of the truly urgent calls. The species embeddings made almost no difference, The results suggest that call-time information helps somewhat in flagging urgent animals, but it is not enough to predict urgency reliably. 

## 2. Data Description
### Source
The data comes from the NYC Urban Park Ranger Animal Condition Response dataset [https://data.cityofnewyork.us/Environment/Urban-Park-Ranger-Animal-Condition-Response/fuhs-xmg2/about_data](url) which I made into the DataFrame [https://raw.githubusercontent.com/kr3701/final-project/refs/heads/main/Urban_Park_Ranger_Animal_Condition_Response_20261218.csv](url). Each row is one call to the Urban Park Rangers about an animal. The file has 9,464 rows and 22 columns, ranging from 2018 to 2026. 

### What Each record contains
Each record has details of the call (date and time, call source, borough), the animal (animal class, species description, species status, number of animals) and the rangers' response (final ranger action, duration of response, hours spent monitoring, whether rehabilitation was involved, etc). Rangers also record the animal's condition as Healthy, Unhealthy, Injured, or DOA.

### Target variable
The target is defined as 1 if 'urgent', meaning that the animal's condition is "Injured" or "DOA", and 0 if it is 'not urgent', meaning it is "Healthy" or "Unhealthy". About 11% of calls have no recorded condition, so they were removed. This leaves 8,407 calls, 40.4% of which are urgent. 

### Missing data
Some columns are mostly empty: Rehabilitator (87.5% missing), Hours spent monitoring (86.3% missing), ACC Intake Number (74.8% missing) and 311SR Number (54.6% missing). Species Status is missing for 1.2% of calls, and 2 calls have no species. The missing Species Statues values were labeled as "Unknown" and missing species as "unknown". 

### Cleaning and features
- Parsed the call date and and time to create "year, month, and hour".
- Lowercased snd trimmed species names. there are 415 unique species names, so the 25 most common were kept and grouped the rest as "other" for the one-hot models.
- Converted the number of animals to a number and capped it at its 99th percentile to limit extreme values.

### Columns excluded to avoid leakage
Fields that describe what happened after the ranger arrived would not be known when a call comes in, so they were not used at predictors: Final Ranger Action, Duration of Response, Hours spent monitoring, Rehabilitator, ACC Intake Number, Animal Monitored, PEP/Police/ESU Response, and 311SR Number. Age is also excluded because rangers may only record it at the scene. 

### Patterns found in exploratory analysis
- **Animal type matters most.**: About 77% of deer calls are urgent, compared with ~55-56% for birds, and ~18% for domestic animals.
- **Call source** varies: calls from the "WBF" source are urgent only ~13% of the time.
- **Borough**: Staten Islands has the highest urgent share of ~49% and the Bronx the lowest with ~36%
- **Time**: urgent shares range from ~33% of calls in June to 51% in February. The share in 2018 (~25%) is lower than in later years (37-46%), which **may** reflect a change in how rangers record conditions.

![Target Distribution](downloads/target.png)
![Urgent Share by Animal Class](downloads/urgent.png)

## 3. Models and Methods
### Prediction task and evaluation split
The task is a binary classification: predicting whether a call involves an urgent animal ('urgent' = 1 for Injured or DOA, 0 for Healthy or Unhealthy) from information available at the time of the call. The 8,407 calls with a recording condition were split into a training set (75%, 6,305 calls) and a test set (25%, 2,102 calls).

### Features and preprocessing
Nine predictors were used:
- **Categorical**: animal class, species (grouped), species status, call source, and boroughs. The 25 most common species were kept and all other species were grouped as "other", which limits the number of dummy columns.
- **Numeric**: year, month, and hour of the call, and the number of animals reported.

Categorical features were one-hot encoded, with categories unseen in training ignored at prediction time. Numeric features had missing values filled with the median, and were standardized for logistic regression, which is sensitive to feature scale. Tree-based models do not need scaling, so it was skipped for the random forest. Each model was built as a scikit-learn pipeline that combines preprocessing and the classifier, so that preprocessing is learned only from the training data.

### Models
Three models were compared:
1. **Baseline**: A dummy classifier that always predicts the most frequent class
2. **Logistic regression.** A linear model that estimates the probability that a call is urgent. It is simple and easy to interpret.
3. **Random forest.** An ensemble of 300 decision trees, each requiring at least 5 calls per leaf, that can capture non-linear patterns and interactions between features, such as the effect of animal class varying by borough.

### Hyperparameter tuning
The random forest was tuned with a grid search ovr maximum tree depth (5, 10, or unlimited) and minimum leaf size (1, 5, or 10), using 5-fold cross validation on the training set and ROC AUC as the scoring metric. The best setting was unlimited depth with a minimum lead size of 5, with a cross-validation AUC of 0.763. This matched the original settings, so the test results were unchanged. 

### Hugging Face species embeddings
To test whether the meaning of a species adds information beyond the one-hot groups, the pre-trained Hugging Face model 'sentence-transformers/all-MiniLM-L6-v2' was used to convert each of the unique species names into a 384-number embedding. Since 384 columns is large relative to about 8,000 calls, principal component analyses (PCA) reduced the embeddings to 10 components. These 10 columns were added to the numeric features and both the logistic regression and random forest were refit with the same split and settings. The embeddings were computed from species names only, never from the target, so they do not leak information about the outcome. 

### Evaluation metrics
Models were compared on the test set using accuracy, precision, recall, F1, and ROC AUC. Accuracy alone can be misleading because 59.6% of calls are not urgent, which is exactly the accuracy of the baseline. The statement "the share of truly urgent calls that are caught" is especially relevant here, since missing an urgent animal is likely costlier than a false alarm. ROC AUC measures how well a model ranks urgent calls above non-urgent calls across all decision thresholds. Confusion matrices were also used to see the counts of correct and incorrect predictions for each class. 

### Implementation
All analysis was done in Python in Google Colab in the EDA and Modeling notebooks, using pandas for data cleaning, scikit-learn for pre-processing, modeling, evaluation, and transformers for the Hugging Face embeddings. The code is split into an EDA notebook and a Modeling notebook in the repository. 

## 4. Results and Interpretation
### Model comparison
Table 1 shows test-set performance for all five models. 

**Table 1. Test-set performance (2,102 calls)**
![Test Set Performance](downloads/table.png)

### Performance relative to the baseline
The baseline reaches 59.5% accuracy only by predicting "not urgent" for every call, so it catches none of the urgent calls (recall of 0) and has an ROC AUC of 0.500, which is equivalent to guessing. Both models improve on this: The random forest raises accuracy by about 12 percentage points (to 71.2%) and ROC AUC to 0.771, and logistic regression reaches 70% and 0.743. Call-time information therefore carries real signal about whether an animal is urgent. 

### Logistic regression versus random forest
The random forest performs slightly better on most measures, with the clearest gap in ROC AUC (0.771 vs. 0.743), which suggests that it ranks urgent calls above non-urgent calls more reliably. The gap in accuracy (1.2 percentage points) and F1 (0.005) are small. With a test set of about 2,100 calls, differences of around 1 percentage point in accuracy within the range of chance variation, so the two models should be considered similar in practice, with the random forest having a small edge over the the logistic regression. Tuning the forest did not change the result. 

### Effect of the Hugging Face embeddings
Adding the species-name embeddings made almost no difference. For the random forest, accuracy rose from 0.712 to 0.716 and AUC from 0.771 to 0.773, while recall fell from 0.614 to 0.596. For logistic regression, accuracy fell slightly (0.7 to 0.695) and AUC rose by 0.002. These changes are within the chance of variation. A likely explanation is that animal class and the 25 most common species already capture most of the information in the species name, leaving little for the embeddings to add. In this case, the pre-trained language model not provide significant improvement. 

### Errors and what they mean in practice
Of the 2,102 test calls, 849 (40.4%) were urgent. The random forest correctly identified 521 of these and missed 328, a recall of 61%, so roughly 39% of urgent animals would have gone unflagged. It also flagged 278 non-urgent calls as urgent, which means that of the 799 calls it labeled urgent, about 65% were truly urgent (precision) and about 35% were false alarms. Logistic regression shows a similar pattern: it caught slightly more urgent calls (530 versus 521) but produced more false alarms (312 versus 278). Missing an urgent animal is probably the more costly error in this setting, so the number of missed urgent calls is the main weakness of both models.

![Confusion Matrix](downloads/confusion_matrix.png)

### Adjusting the decision threshold
By default, a call is labeled urgent when the model's predicted probability is at least 0.5. Table 2 shows how the random forest's performance changes at other cutoffs.

**Table 2. Random forest performance at different thresholds (test set)**

![Features Importance Plot](downloads/features_importance.png)

Lowering the threshold trades precision for recall. At 0.3, the model catches 83.5% of urgent calls (compared with 61.4% at 0.5), which would reduce the number of missed urgent animals from 328 to roughly 140. The cost is more false alarms: precision falls to 55.1% and accuracy to 65.9%, which is still above the 59.6% baseline. Raising the threshold to 0.6 has the opposite effect: 74.5% of flagged calls are truly urgent, but only 41.2% of urgent calls are caught. The best threshold depends on how costly a missed urgent animal is compared with an unnecessary dispatch, which is a decision for the Rangers and not something the data can settle. These thresholds were evaluated on the test set to illustrate the trade-off. A threshold chosen for real use should be selected on separate validation data.

### Which features matter
The importance scores are low and spread out (the top feature scores 0.099), so no single feature dominates the predictions. The top four are numeric: month of the call (0.099), hour (0.072), number of animals (0.070), and year (0.070). Next come animal class (birds and small mammals), species status (domestic and native), raccoons, and the "WBF" call source. Several of these match patterns in the exploratory analysis: the share of urgent calls varied by month (from about 33% in June to 51% in February) and by year, was far lower for domestic animals, and was lower for the WBF call source. Importance scores for random forests tend to favor numeric features, which offer many possible split points, so the high ranking of month, hour, and year should be interpreted with caution. Also, each animal class and species is split into separate columns by one-hot encoding, which lowers the score of each individual category. The scores show which features the model relied on, not what causes an animal to be urgent.

### Overal interpretation
Overall, the models predict urgency better than chance and better than the baseline, but they definitely not reliable: about 71% accuracy and an AUC of about 0.77 mean that a substantial number of calls would be misclassified. This is plausible given the available information. The models see only basic facts about the call (what kind of animal, where, when, and who reported it), and not the animal's actual state, which rangers judge on arrival and record using their own discretion. Differences in how rangers record conditions, including the lower share of urgent calls in 2018, add further noise. The models are therefore better suited to flagging calls for closer attention than to deciding on their own how to respond. 

## 5. Conclusion and Next Steps
### Summary
The project asked whether information available at the time of a call to the NYC Urban Park Rangers can predicy whether the animal involved is urgent (Injured or DOA) or not injured (Healthy or Unhealthy). Using 8,407 calls from 2018-2026, a baseline, a logistic regression, and a random forest were compared, and a pre-trained Hugging Face sentence-embedding model was tested as a way to add information from species names. Outcome-related fields such as the final rager action and the duration of the response were excluded so that the models used only information known when a call comes in.

The main findings are:
- Both models beat the baseline, which reaches 59.6% accuracy by always predicting "not urgent". the best model is the random forest which reached 71.2% accuracy and an ROC AUC of 0.771, and logistic regression is close behind (70% and 0.743)
- The models catch only about 60% of urgent calls, so a substantial share of urgent animals would be missed if the model were used alone.
- The Hugging Face species embedding did not significantly improve either mode, which suggests that animal class and the most common species already capture most of the useful information in species names.

Overall, call-time information carries some signam about urgency, but not enough for the models to be relied on to decide how to respond. They are better suited to flagging calls for extra attention. 

### Limitations
- **Limited information at call time.** The predictors describe the type of animal, the location, the time, and the call source, but not the animal's actual state, which rangers assess on arrival.
- **Subjective labels.** The animal condition is recorded by rangers, and recording practices may vary between people and over time. The lower share of urgent calls in 2018 may reflect such a difference.
- **Missing outcomes.** About 11% of calls had no recorded condition and were removed. If these calls differ from the rest, the results may not represent all calls.
- **A single train/test split.** The results come from one split of about 2,100 test calls, so small differences between models (about one percentage point) should not be over-interpreted.

### Next Steps
1. **Adjust the decision threshold.** Lowering the probability cutoff for calling a case urgent would increase recall at the cost of precision. The right balance depends on how the Rangers weigh a missed urgent animal against an unnecessary dispatch. (In this analysis, lowering the cutoff from 0.5 to 0.3 raised recall from 61% to 84% while precision fell from 65% to 55%.)
2. **Use stronger validation.** Repeated cross-validation, or a time-based split (training on earlier years and testing on later ones), would give a more reliable estimate and show whether the model holds up as recording practices change.
3. **Try other models and features.** Gradient boosting models could be tested, as well as more detailed location information (such as the specific park) and weather data, which may relate to animal condition.
4. **Examine the missing and early data.** Investigating why 11% of calls lack a condition, and why 2018 differs from later years, could improve the target definition and reduce noise.
