"""
Comparing a Decision Tree against K-Nearest Neighbour on bank marketing data.

COMP 30043.1 Machine Intelligence Systems, CW2 Task 1.

Dataset: Bank Marketing Dataset from Kaggle (bank.csv), 11,162 client records and
17 columns. The target column is 'deposit' and it answers yes or no depending on
whether the client subscribed to a term deposit after a phone call.

The cells below run in the same order as the notebook and print every number that
appears in the report.
"""

# ---------------------------------------------------------------------------
# STEP 1: import everything the project needs
# ---------------------------------------------------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("Libraries imported successfully!")


# ---------------------------------------------------------------------------
# STEP 2: load the file and check that it arrived with the shape I expected
# ---------------------------------------------------------------------------
# I wrote this in Colab, where the file sits at /content/bank.csv. Reading it
# by name instead works in both places: Colab's working directory is /content,
# and on a laptop the file just needs to sit beside this script.
df = pd.read_csv('bank.csv')

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)          # (11162, 17)


# ---------------------------------------------------------------------------
# STEP 3: look at the data before changing anything
# ---------------------------------------------------------------------------
# First five rows, just to see what the columns actually contain.
df.head()

# info() gives the column names, how many values are filled in and each dtype.
# Seven columns are int64 and ten are object, which tells me straight away that
# the text columns will have to be encoded before any model can use them.
df.info()


# ---------------------------------------------------------------------------
# STEP 4: missing values
# ---------------------------------------------------------------------------
# The brief asks for null values to be identified and handled. Every column
# comes back as zero here, so there is nothing to impute and I am not going to
# pretend otherwise.
print(df.isnull().sum())


# ---------------------------------------------------------------------------
# STEP 5: summary statistics for the numeric columns
# ---------------------------------------------------------------------------
# describe() gives the quartiles I later use for the interquartile range rule.
df.describe()


# ---------------------------------------------------------------------------
# STEP 6: how balanced is the target?
# ---------------------------------------------------------------------------
# 5,873 clients said no and 5,289 said yes. That is close to even, which means
# accuracy is a fair measure to quote for this dataset.
print(df['deposit'].value_counts())

sns.countplot(x='deposit', data=df)
plt.title('Deposit Distribution')
plt.show()


# ---------------------------------------------------------------------------
# STEP 7: outlier check with a boxplot
# ---------------------------------------------------------------------------
# These four columns have the widest spread. The plot shows long upper tails on
# balance, duration and campaign. I decided to keep those points: a customer
# with a large balance is a real customer, not a data entry mistake.
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[['age', 'balance', 'duration', 'campaign']])
plt.title('Outliers Detection Using Boxplot')
plt.xlabel('Features')
plt.ylabel('Values')
plt.show()


# ---------------------------------------------------------------------------
# STEP 8: separate the inputs from the target
# ---------------------------------------------------------------------------
X = df.drop('deposit', axis=1)      # 16 input columns
y = df['deposit']                   # the column I am trying to predict

print(X.shape)                      # (11162, 16)
print(y.shape)                      # (11162,)


# ---------------------------------------------------------------------------
# STEP 9: split into training and testing data
# ---------------------------------------------------------------------------
# stratify=y keeps the same yes/no proportion in both halves, so the test set is
# not accidentally easier or harder than the training set. random_state fixes the
# split so the numbers in my report can be reproduced.
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training:", X_train.shape)   # (8929, 16)
print("Testing:", X_test.shape)     # (2233, 16)


# ---------------------------------------------------------------------------
# STEP 10: preprocessing
# ---------------------------------------------------------------------------
# Two different jobs have to happen on two different groups of columns, so a
# ColumnTransformer handles each group separately.
#
#   OneHotEncoder  -> turns each text category into its own 0/1 column. I used
#                     one hot rather than label encoding because job and month
#                     have no natural order, and numbering them would invent one.
#   StandardScaler -> puts the numeric columns on the same scale. KNN measures
#                     distance, and balance runs into the thousands while
#                     campaign rarely passes ten, so without scaling the balance
#                     column would decide almost every neighbour.
categorical_cols = X.select_dtypes(
    include=['object', 'category']
).columns.tolist()

numerical_cols = X.select_dtypes(
    include=np.number
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ('num', StandardScaler(), numerical_cols)
    ]
)

print("Preprocessing configured successfully!")


# ---------------------------------------------------------------------------
# STEP 11: Decision Tree
# ---------------------------------------------------------------------------
# Putting the preprocessing inside the Pipeline matters. It means the scaler is
# fitted on the training data only, so nothing from the test set leaks into the
# model before it is evaluated.
dt_model = Pipeline([
    ('preprocessing', preprocessor),
    ('classifier', DecisionTreeClassifier(random_state=42))
])

dt_model.fit(X_train, y_train)

print("Decision Tree trained successfully!")


# ---------------------------------------------------------------------------
# STEP 12: how well does the tree do on data it has never seen?
# ---------------------------------------------------------------------------
y_pred_dt = dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, y_pred_dt)

print("Decision Tree Accuracy:", dt_accuracy)
print(classification_report(y_test, y_pred_dt))


# ---------------------------------------------------------------------------
# STEP 13: confusion matrix for the tree
# ---------------------------------------------------------------------------
# The diagonal holds the correct answers. The off diagonal is where the model
# went wrong, and the bottom left corner is the one that costs the bank money:
# a client who would have subscribed but was predicted as a refusal.
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_dt,
    cmap='Blues'
)
plt.title('Decision Tree Confusion Matrix')
plt.show()


# ---------------------------------------------------------------------------
# STEP 14: K-Nearest Neighbour
# ---------------------------------------------------------------------------
# Same preprocessing, different classifier, so the comparison is fair.
knn_model = Pipeline([
    ('preprocessing', preprocessor),
    ('classifier', KNeighborsClassifier(n_neighbors=5))
])

knn_model.fit(X_train, y_train)

print("KNN trained successfully!")


# ---------------------------------------------------------------------------
# STEP 15: KNN results
# ---------------------------------------------------------------------------
y_pred_knn = knn_model.predict(X_test)
knn_accuracy = accuracy_score(y_test, y_pred_knn)

print("KNN Accuracy:", knn_accuracy)
print(classification_report(y_test, y_pred_knn))


# ---------------------------------------------------------------------------
# STEP 16: confusion matrix for KNN
# ---------------------------------------------------------------------------
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_knn,
    cmap='Greens'
)
plt.title('KNN Confusion Matrix')
plt.show()


# ---------------------------------------------------------------------------
# STEP 17: put the two accuracies side by side
# ---------------------------------------------------------------------------
results = pd.DataFrame({
    'Model': ['Decision Tree', 'KNN'],
    'Accuracy': [dt_accuracy, knn_accuracy]
})

print(results)

sns.barplot(
    data=results,
    x='Model',
    y='Accuracy'
)
plt.title('Decision Tree vs KNN Accuracy')
plt.ylim(0, 1)
plt.show()


# ---------------------------------------------------------------------------
# STEP 18: state the winner rather than leaving it to the reader
# ---------------------------------------------------------------------------
if dt_accuracy > knn_accuracy:
    print("Best Model: Decision Tree")

elif knn_accuracy > dt_accuracy:
    print("Best Model: KNN")

else:
    print("Both models have equal accuracy")


# ---------------------------------------------------------------------------
# STEP 19: draw the tree
# ---------------------------------------------------------------------------
# The tree was grown without a depth limit, so the whole thing is far too wide to
# read. max_depth=3 here only limits what is drawn, not what was trained, and
# three levels is enough to show the root node and the first splits.
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

plt.figure(figsize=(20, 10))

plot_tree(
    dt_model.named_steps['classifier'],
    max_depth=3,
    feature_names=dt_model.named_steps['preprocessing'].get_feature_names_out(),
    class_names=['no', 'yes'],
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title('Decision Tree Visualization')
plt.show()


# ---------------------------------------------------------------------------
# STEP 20: choosing k
# ---------------------------------------------------------------------------
# The brief asks for accuracy plotted for k = 1 to 20. Each k is trained from
# scratch inside the same pipeline so the preprocessing stays identical.
k_values = range(1, 21)
accuracies = []

for k in k_values:
    model = Pipeline([
        ('preprocessing', preprocessor),
        ('classifier', KNeighborsClassifier(n_neighbors=k))
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracies.append(accuracy_score(y_test, predictions))

plt.figure(figsize=(10, 5))
plt.plot(k_values, accuracies, marker='o')
plt.xlabel('Number of Neighbors (k)')
plt.ylabel('Accuracy')
plt.title('KNN Accuracy for k = 1 to 20')
plt.xticks(list(k_values))
plt.grid(True)
plt.show()
