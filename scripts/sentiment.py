import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv(r"C:\Users\supri\OneDrive\Desktop\projectint\dataset\Tweets.csv")

# Convert 'tweet_created' to datetime immediately
df['tweet_created'] = pd.to_datetime(df['tweet_created'])
# Fill missing values
df['tweet_location'] = df['tweet_location'].fillna('Unknown')
df['user_timezone'] = df['user_timezone'].fillna('Unknown')
df['negativereason'] = df['negativereason'].fillna('Unknown')
df['negativereason_confidence'] = df['negativereason_confidence'].fillna(0)
df['tweet_coord'] = df['tweet_coord'].fillna('Unknown')
# Drop unnecessary columns
df.drop(columns=['airline_sentiment_gold', 'negativereason_gold'], inplace=True)

# Check for duplicates and drop them
print("Duplicate rows before drop:", df.duplicated().sum())
df = df.drop_duplicates()
print("Duplicate rows after drop:", df.duplicated().sum())

# Sort by tweet creation time
df = df.sort_values(by='tweet_created')

# Display if any nulls remain (should be 0)
print("Null values after cleaning:")
print(df.isnull().sum())

# Grouping and counts
print("Sentiment counts:")
print(df['airline_sentiment'].value_counts())

print("\nAirline-wise sentiment counts:")
print(df.groupby(['airline', 'airline_sentiment']).size().unstack())

print("\nNegative reasons counts:")
print(df['negativereason'].value_counts())

 # Set tweet_created as index for time series analysis
df.set_index('tweet_created', inplace=True)
tweets_by_time = df.resample('D').size()
df.reset_index(inplace=True)

# Save cleaned data and daily counts (uncomment to save)
# df.to_csv(r"C:\Users\supri\OneDrive\Desktop\projectint\dataset\cleaned_tweets.csv", index=False)
# tweets_by_time.to_csv(r"C:\Users\supri\OneDrive\Desktop\projectint\dataset\daily_tweet_counts.csv")

# Plot: Sentiment Counts
plt.figure(figsize=(8,5))
df['airline_sentiment'].value_counts().plot(kind='bar', color=['red', 'yellow', 'green'])
plt.title('Sentiment Counts')
plt.xlabel('Sentiment')
plt.ylabel('Number of Tweets')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Plot: Airline-wise sentiment stacked bar chart
plt.figure(figsize=(12,7))
airline_sentiment = df.groupby(['airline', 'airline_sentiment']).size().unstack()
airline_sentiment.plot(kind='bar', stacked=True, figsize=(12,7), colormap='Paired')
plt.title("Sentiment per Airline")
plt.ylabel("Tweet Count")
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Plot: Tweet frequency over time
plt.figure(figsize=(14,6))
tweets_by_time.plot()
plt.title("Tweet Frequency Over Time")
plt.xlabel("Date")
plt.ylabel("Tweet Count")
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

# Plot: Sentiment distribution pie chart with dynamic counts
sentiment_counts = df['airline_sentiment'].value_counts()
labels = sentiment_counts.index.str.capitalize()
sizes = sentiment_counts.values
colors = ['red', 'yellow', 'green']  

plt.figure(figsize=(6,6))
plt.pie(
    sizes,
    labels=labels,
    autopct='%1.1f%%',
    startangle=140,
    colors=colors,
    wedgeprops={'edgecolor':'black'}
)
plt.title('Sentiment Distribution')
plt.axis('equal')  # Make pie chart circular
plt.show()
