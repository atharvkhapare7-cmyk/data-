import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("imdb_top_1000.csv")

# Convert year to numeric
df["Released_Year"] = pd.to_numeric(df["Released_Year"], errors="coerce")

# -----------------------------
# Basic Information
# -----------------------------
print("Total Movies:", len(df))

print("\nColumns:")
print(df.columns)

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Rating Analysis
# -----------------------------
print("\nAverage IMDb Rating:", round(df["IMDB_Rating"].mean(), 2))
print("Highest Rating:", df["IMDB_Rating"].max())
print("Lowest Rating:", df["IMDB_Rating"].min())

# Top 10 Rated Movies
top_movies = df.sort_values(by="IMDB_Rating", ascending=False).head(10)

print("\nTop 10 Rated Movies")
print(top_movies[["Series_Title", "IMDB_Rating"]])

# -----------------------------
# Genre Analysis
# -----------------------------
genre_count = df["Genre"].value_counts()

plt.figure(figsize=(10,5))
genre_count.head(10).plot(kind="bar", color="skyblue")
plt.title("Top 10 Movie Genres")
plt.xlabel("Genre")
plt.ylabel("Number of Movies")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -----------------------------
# IMDb Rating Distribution
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(df["IMDB_Rating"], bins=15, kde=True)
plt.title("IMDb Rating Distribution")
plt.xlabel("IMDb Rating")
plt.show()

# -----------------------------
# Year-wise Average Rating
# -----------------------------
year_rating = df.groupby("Released_Year")["IMDB_Rating"].mean()

plt.figure(figsize=(10,5))
year_rating.plot(marker="o")
plt.title("Average IMDb Rating by Release Year")
plt.xlabel("Released Year")
plt.ylabel("Average Rating")
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# Votes vs Rating
# -----------------------------
plt.figure(figsize=(8,5))
sns.scatterplot(
    x="No_of_Votes",
    y="IMDB_Rating",
    data=df
)
plt.title("Votes vs IMDb Rating")
plt.xlabel("Number of Votes")
plt.ylabel("IMDb Rating")
plt.show()

# -----------------------------
# Top 10 Directors
# -----------------------------
director_count = df["Director"].value_counts().head(10)

plt.figure(figsize=(10,5))
director_count.plot(kind="bar", color="orange")
plt.title("Top 10 Directors by Number of Movies")
plt.xlabel("Director")
plt.ylabel("Movies")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# -----------------------------
# Top 10 Highest Voted Movies
# -----------------------------
top_votes = df.sort_values(by="No_of_Votes", ascending=False).head(10)

plt.figure(figsize=(10,5))
sns.barplot(
    x="No_of_Votes",
    y="Series_Title",
    data=top_votes
)
plt.title("Top 10 Most Voted Movies")
plt.xlabel("Votes")
plt.ylabel("Movie")
plt.tight_layout()
plt.show()

# -----------------------------
# Correlation Heatmap
# -----------------------------
numeric_cols = df.select_dtypes(include="number")

plt.figure(figsize=(8,6))
sns.heatmap(
    numeric_cols.corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# -----------------------------
# Summary Report
# -----------------------------
print("\n========== SUMMARY REPORT ==========")
print("Total Movies :", len(df))
print("Most Common Genre :", df["Genre"].mode()[0])
print("Average IMDb Rating :", round(df["IMDB_Rating"].mean(), 2))
print("Highest Rated Movie :", df.loc[df["IMDB_Rating"].idxmax(), "Series_Title"])
print("Most Voted Movie :", df.loc[df["No_of_Votes"].idxmax(), "Series_Title"])
print("Top Director :", df["Director"].mode()[0])