import pandas as pd
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load Dataset
data = pd.read_csv("emails.csv")

texts = data["text"]
labels = data["spam"]  # 1 = Spam, 0 = Ham

# 2. Define spam word list
spam_words_list = [
    "free", "win", "winner", "cash", "money", "offer",
    "buy", "cheap", "credit", "loan", "click",
    "limited", "urgent", "deal", "prize"
]

# 3. Feature extraction
def extract_features(email):
    words = email.lower().split()
    length = len(words)
    spam_count = sum(1 for w in words if w in spam_words_list)
    spam_density = (spam_count / length) * 100 if length > 0 else 0
    return spam_density, length

# 4. Define Fuzzy Variables
spam_density = ctrl.Antecedent(np.arange(0, 101, 1), 'spam_density')
email_length = ctrl.Antecedent(np.arange(0, 2001, 1), 'email_length')
spam_score = ctrl.Consequent(np.arange(0, 101, 1), 'spam_score')

# Membership functions
spam_density['low'] = fuzz.trimf(spam_density.universe, [0, 0, 20])
spam_density['medium'] = fuzz.trimf(spam_density.universe, [10, 40, 70])
spam_density['high'] = fuzz.trimf(spam_density.universe, [60, 100, 100])

email_length['short'] = fuzz.trimf(email_length.universe, [0, 0, 300])
email_length['medium'] = fuzz.trimf(email_length.universe, [200, 600, 1000])
email_length['long'] = fuzz.trimf(email_length.universe, [800, 2000, 2000])

spam_score['ham'] = fuzz.trimf(spam_score.universe, [0, 0, 40])
spam_score['possible'] = fuzz.trimf(spam_score.universe, [30, 50, 70])
spam_score['spam'] = fuzz.trimf(spam_score.universe, [60, 100, 100])

# 5. Fuzzy Rules
rule1 = ctrl.Rule(spam_density['low'] & email_length['long'], spam_score['ham'])
rule2 = ctrl.Rule(spam_density['medium'], spam_score['possible'])
rule3 = ctrl.Rule(spam_density['high'], spam_score['spam'])
rule4 = ctrl.Rule(spam_density['low'] & email_length['short'], spam_score['possible'])
rule5 = ctrl.Rule(spam_density['low'] & email_length['medium'], spam_score['ham'])

spam_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5])
spam_detector = ctrl.ControlSystemSimulation(spam_ctrl)

# 6. Apply fuzzy system on dataset
y_true = []
y_pred = []

for text, label in zip(texts, labels):
    spam_detector = ctrl.ControlSystemSimulation(spam_ctrl)

    density, length = extract_features(text)

    spam_detector.input['spam_density'] = density
    spam_detector.input['email_length'] = min(length, 2000)

    spam_detector.compute()

    score = spam_detector.output['spam_score']
    prediction = 1 if score >= 50 else 0

    y_true.append(label)
    y_pred.append(prediction)


# 7. Performance Evaluation
print("\nFUZZY SPAM DETECTION PERFORMANCE")
print("Accuracy :", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall   :", recall_score(y_true, y_pred))
print("F1-Score :", f1_score(y_true, y_pred))