from catboost.datasets import titanic
import pandas as pd

train_df, _ = titanic()
df = train_df[['Pclass', 'Sex', 'Age']]
df['Age'] = df['Age'].fillna(df['Age'].mean())

# 对 Sex 列进行 One-Hot 编码
df = pd.get_dummies(df, columns=['Sex'], prefix='Sex')

df.to_csv('titanic.csv', index=False)
print("V3 数据集已生成（已进行 One-Hot 编码）！")
