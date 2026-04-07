import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Step 1: Load dataset
# Example dataset: data/customer_feedback.csv
# Columns: Date, CustomerID, Feedback, Rating
df = pd.read_csv("data/customer_feedback.csv")

# Step 2: Sentiment scoring
def get_sentiment(text):
    analysis = TextBlob(str(text))
    return analysis.sentiment.polarity  # Range: -1 (negative) to +1 (positive)

df["SentimentScore"] = df["Feedback"].apply(get_sentiment)
df["SentimentLabel"] = df["SentimentScore"].apply(
    lambda x: "Positive" if x > 0 else ("Negative" if x < 0 else "Neutral")
)

# Step 3: Summary statistics
sentiment_counts = df["SentimentLabel"].value_counts()
print("Sentiment distribution:")
print(sentiment_counts)

# Step 4: Visualization - Bar chart
plt.figure(figsize=(6,4))
sentiment_counts.plot(kind="bar", color=["green","red","gray"])
plt.title("Customer Feedback Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# Step 5: Visualization - Word cloud for negative feedback
negative_feedback = " ".join(df[df["SentimentLabel"]=="Negative"]["Feedback"].astype(str))
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(negative_feedback)

plt.figure(figsize=(10,6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud - Negative Feedback")
plt.show()
