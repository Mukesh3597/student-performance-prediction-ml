import pandas as pd

# 1) Load
df = pd.read_csv("data/StudentsPerformance.csv")




# 2) (Optional) Outlier removal - IQR method
# NOTE: तुमने IQR removal का final code यहाँ paste नहीं किया था,
# इसलिए यहाँ सिर्फ placeholder है (तुम अपना वही code यहाँ paste कर देना).
# ----- PASTE YOUR IQR OUTLIER REMOVAL CODE BELOW -----
# Example columns (tumne scores wale use kiye the):
# cols = ['math score', 'reading score', 'writing score']
# for col in cols:
#     Q1 = df[col].quantile(0.25)
#     Q3 = df[col].quantile(0.75)
#     IQR = Q3 - Q1
#     lower_bound = Q1 - 1.5 * IQR
#     upper_bound = Q3 + 1.5 * IQR
#     df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
# -----------------------------------------------------

# 3) PASS/FAIL column (यह EXACT वही है जो तुमने लिखा)
df['pass'] = (
    (df['math score'] >= 35) &
    (df['reading score'] >= 35) &
    (df['writing score'] >= 35)
).map({True: 'Pass', False: 'Fail'})

# 4) One-Hot Encoding
# तुम्हारे dataset में column का exact नाम "test preparation course" होता है,
# और तुमने parental level भी encode किया था
df = pd.get_dummies(
    df,
    columns=['gender', 'race/ethnicity', 'lunch','test preparation course', 'pass', 'parental level of education'],
    dtype=int
)

# 5) Target + Drop (तुम्हारे concept के हिसाब से)
y = df['pass_Pass']
X = df.drop(['pass_Fail', 'pass_Pass'], axis=1)

# 6) Save processed data (optional but useful)
processed = X.copy()
processed['target'] = y
processed.to_csv("data/processed_students.csv", index=False)

print("Saved: data/processed_students.csv")
print("X shape:", X.shape, "| y shape:", y.shape)
