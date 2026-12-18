# Hotel_booking_outcome_prediction

Three-class prediction of hotel booking outcomes (Check-Out / Canceled / No-Show) using booking-time data only. Eight models tuned on a business cost matrix instead of only balanced accuracy; the chosen Random Forest cuts expected cost from €42.5 to €15.9 per booking (−63%). Python, scikit-learn.

# Will this booking check out?
 
Predicting hotel booking outcomes — **Check-Out**, **Canceled** or **No-Show** — using only the information available at the moment the booking is made, so revenue managers can plan overbooking, deposits and staffing before the guest ever arrives.
 
Supervised machine learning project. Three-class classification on ~119,000 bookings from two hotels in Portugal, with models tuned on the **business cost of each mistake** rather than on balanced accuracy alone.
 
**Headline result:** a cost-tuned Random Forest cuts the expected cost of a wrong prediction from **€42.5 to €15.9 per booking (−63%)** against the "always assume the guest shows up" baseline, at 86% accuracy and 0.648 balanced accuracy.
 
---
 
## Overview
 
The analysis uses ~119,000 annual bookings from two hotels in Portugal to answer three questions:
 
1. Can a booking's final outcome be predicted from information available **at booking time only**, once every leakage-prone column is removed?
2. Which model minimises the **business cost** of a wrong prediction, rather than the count of wrong predictions?
3. Which booking characteristics drive each outcome, and can any of them be dropped without losing accuracy?
 
---
 
## Why cost and not accuracy
 
63% of bookings end in Check-Out, so a model that blindly predicts Check-Out every time already scores 63% accuracy, and is useless, because it never flags a single cancellation. Worse, the three mistakes do not cost the hotel the same amount: an empty room is lost revenue forever, while a false alarm on a guest who does show up only costs the price of one night if the hotel overbooks.
 
So every model in this project is tuned on a **cost matrix** built from the data's average booking value (€360 = rate × nights) and a false-alarm cost of one median night:
 
| Actual ↓ / Predicted → | Canceled | Check-Out | No-Show |
|---|---|---|---|
| **Canceled** | €0 | €108 | €108 |
| **Check-Out** | €95 | €0 | €95 |
| **No-Show** | €180 | €360 | €0 |
 
Each booking is then predicted as the outcome with the **lowest expected cost**, not the most likely class. Balanced accuracy is recorded alongside the cost in the same cross-validation.
 
> The three cost factors are team assumptions, not figures from the hotels. They are documented in the notebook and are the first thing to replace with real numbers before any of this is used in practice.
 
---
 
## Data
 
[Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) — Antonio, Almeida & Nunes (2019). Two hotels in Portugal (a resort in the Algarve and a city hotel in Lisbon), arrivals from July 2015 to August 2017, guest identifiers removed.
 
The notebook loads the data straight from the [TidyTuesday](https://github.com/rfordatascience/tidytuesday) mirror, so it runs with no manual download.
 
| | |
|---|---|
| Raw | 119,390 bookings × 32 columns |
| Cleaned | 119,386 bookings × 25 columns |
| Target | `reservation_status` — Check-Out 63% · Canceled 36% · No-Show 1% |
| Features | 13 categorical + 11 numeric → 956 columns after one-hot encoding |
| Split | 75 / 25 stratified (89,539 train · 29,847 test), 5-fold stratified CV on train only |
 
### Definitions
 
- **Booking time** — the moment the reservation is created. Anything the hotel could not know then is excluded, however well it predicts.
- **Outcome** (`reservation_status`) — Check-Out (the guest arrives and stays), Canceled, or No-Show.
- **Cost per booking** — the average euro cost of a model's mistakes under the cost matrix above. Lower is better; always predicting Check-Out costs 42.5.
- **Minimum expected-cost rule** — each booking is predicted as the class with the lowest expected cost (predicted probabilities × cost matrix), not as the most likely class.
- **Balanced accuracy** — the mean recall across the three classes, so No-Show weighs as much as Check-Out. Plain accuracy is reported alongside but never used to choose a model.
- **Baseline** — a dummy classifier that always predicts Check-Out. Every model is judged against it.
 
### Cleaning: one rule, applied consistently
 
The prediction is made **at booking time**, so only information known at that moment is kept. Nine columns were dropped for leakage, in three tiers:
 
- **Direct leakage** — `is_canceled`, `reservation_status_date` reveal the target itself.
- **Post-booking information** — `assigned_room_type`, `booking_changes`, `days_in_waiting_list` reflect events after the booking.
- **Precautionary exclusions** — `deposit_type`, `adr`, `required_car_parking_spaces`, `total_of_special_requests` may have been updated after booking and cannot be verified from this snapshot.
 
That last tier mattered: in the raw data, 99.3% of `Non Refund` bookings end as Canceled or No-Show — by far the strongest pattern in the dataset. The notebook reports it as descriptive context and keeps it out of every model, because the paper's definition counts payments made up to the cancellation or arrival date, which is not available when the prediction is needed.
 
Missing `agent`, `company` and `country` values were given their own labels rather than imputed, `Undefined` meals were merged into `SC`, duplicate rows were kept (no customer IDs exist, so identical rows may be different bookings), and only the four rows with missing `children` were dropped. No value was imputed using statistics from the data, so nothing was learned before the train/test split.
 
---
 
## What the data says
 
- **Cancellations are booked months earlier.** Median lead time is 115 days for canceled bookings vs 46 for check-outs. No-Shows look like check-outs (31 days), which is the first sign they will be the hard class.
- **The property matters.** City Hotel cancels at 40.6%, the resort at 27.0%.
- **Channel matters more.** Canceled + No-Show runs from 15.5% (Direct) to 60.9% (Groups). Groups are 16.5% of bookings but 27.7% of all cancellations.
- **One prior cancellation is a red flag.** 33.9% risk with no history, 94.5% with exactly one previous cancellation.
- **Season matters least.** 30.4% (January) to 42.0% (June); a much narrower spread than segment.
 
All exploratory figures use training rows only; the test set stays unseen until the final evaluation.
 
---
 
## Models
 
Eight models, one shared protocol: same split, same preprocessing pipeline, same 5 folds, same cost scorer, tuned on train only, evaluated once on test.
 
| Model | Test cost / booking | Balanced accuracy |
|---|---|---|
| **Stacking** (all 7 base models) | **15.6** | 0.645 |
| **Random Forest** ← chosen | **15.9** | **0.648** |
| Gradient Boosting (HistGB) | 17.4 | 0.643 |
| Decision Tree | 19.1 | 0.621 |
| KNN | 22.7 | 0.563 |
| Logistic Regression | 23.4 | 0.552 |
| Linear SVM (calibrated) | 23.6 | 0.535 |
| Naive Bayes | 31.7 | 0.480 |
| *Baseline (always Check-Out)* | *42.5* | *0.333* |
 
**Why Random Forest over Stacking.** Stacking wins by 2% on cost (15.6 vs 15.9) and loses on balanced accuracy, but it takes ~40 minutes to build on top of ~54 minutes of base-model tuning, and it runs all seven models to score each new booking (2.2 ms vs 0.03 ms, ~70× slower). The gain does not pay for the complexity.
 
### Three side experiments
 
- **Tuning methods** (same 9 candidates, same folds, same scorer): grid search 16.66 and halving grid 16.56 both found the best setting; both random searches landed on `min_samples_leaf=2` and a worse cost (~17.6). With 9 draws from a range of 1–20, random search simply had little chance of hitting the right value.
- **Class imbalance**: random oversampling (3/5/10/20%), undersampling and class weights, with and without probability correction. Best result 16.6 vs 16.7 for the original data, inside fold-to-fold variation, so the original data was kept.
- **Feature selection**: Lasso coefficients, impurity importance and permutation importance all point to `country`, `agent`, `customer_type`, `lead_time` and `market_segment`. Only one column (`babies`) could be dropped without changing the cost (16.61 vs 16.66), so all 24 features were kept.
 
---
 
## Final model and results
 
`RandomForestClassifier(n_estimators=100, max_depth=None, min_samples_leaf=1)`, minimum expected-cost decision rule, evaluated once on the 29,847 held-out bookings.
 
| Metric | Value | Baseline |
|---|---|---|
| Cost per booking | **15.9** (95% CI 15.4–16.4) | 42.5 |
| Balanced accuracy | **0.648** (95% CI 0.631–0.665) | 0.333 |
| Accuracy | 86% | 63% |
| Macro-F1 | 0.671 | — |
| ROC-AUC (macro, OvR) | 0.89 | — |
 
| Class | Recall | Precision | PR-AUC |
|---|---|---|---|
| Check-Out | 90% | 88% | 0.96 |
| Canceled | 80% | 82% | 0.92 |
| No-Show | 24% | 43% | 0.27 |
 
**On No-Show, honestly:** the model finds 73 of 302 no-shows. At 1% of bookings and with a lead-time profile nearly identical to check-outs, this class is not reliably predictable from booking-time data here. It is reported as a watch list, not as a decision rule.
 
---
 
## Limitations
 
- **37% of test bookings also appear in the training set** as identical rows. Without customer identifiers they cannot be grouped, so the test score is likely optimistic. Splitting duplicates together is the first fix.
- **Two hotels, one country, 2015–2017.** Nothing here transfers to another market without retraining.
- **The split is random, not chronological.** A production model should be validated forward in time.
- **The three cost factors are assumptions** (see the cost matrix above).
- **`country` is the single strongest predictor** (shuffling it raises cost by 15.2), but it may be confirmed only at check-in and a model that prices risk by nationality raises a fairness question a hotel would need to answer before deploying it.
 
---
 
## Recommendations
 
1. **Plan overbooking with a safety margin** sized on the Canceled predictions (80% recall, 82% precision), highest for Groups and long-lead-time bookings at the city hotel.
2. **Treat No-Show predictions as a watch list**, not an action trigger: confirmation calls or guarantees, not denied rooms.
3. **Replace the assumed cost factors with the hotel's own** before the model drives any decision. The cost matrix is one object in the notebook; everything downstream re-tunes from it.
 
---
 
## Tools
 
Python (pandas, NumPy, scikit-learn, SciPy), with seaborn and matplotlib for the figures, in Jupyter / Google Colab. No database or external pipeline. The dataset loads from a public URL and the whole analysis lives in one notebook.
 
---
 
## Contributors
 
- Alejandra Hurtado
- Muhammad Azaan
- Emanuele Borroni
- Michael Pan
- Jingyu Zhang
  
## References
 
- Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.* Data in Brief, 22, 41–49.
 
