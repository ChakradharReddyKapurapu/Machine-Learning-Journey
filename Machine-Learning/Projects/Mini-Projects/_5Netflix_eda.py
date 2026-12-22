"""
Netflix Exploratory Data Analysis (EDA)
---------------------------------------
VS Code setup:
1. Keep this Python file and netflix_titles.csv in the same folder.
2. Install the required libraries:
   python -m pip install pandas numpy matplotlib seaborn wordcloud
3. Run:
   python netflix_eda.py
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS


# ----------------------------- 1. LOAD DATA -----------------------------

# Reads netflix_titles.csv from the same folder as this Python file.
DATA_PATH = Path(__file__).resolve().parent.parent / "Datasets" / "netflix_titles.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

netflix_df = pd.read_csv(DATA_PATH)


print("\n========== DATASET PREVIEW ==========")
print(netflix_df.head())

print("\n========== DATASET INFORMATION ==========")
netflix_df.info()

print("\n========== INITIAL MISSING VALUES ==========")
print(netflix_df.isnull().sum())

print("\nInitial dataset shape:", netflix_df.shape)


# ----------------------------- 2. DATA CLEANING -----------------------------

# Fill missing director and cast values.
netflix_df["director"] = netflix_df["director"].fillna("Unknown")
netflix_df["cast"] = netflix_df["cast"].fillna("Unknown")

# Fill missing country values using the mode, as in the original analysis.
# Note: this can bias country-level analysis; "Unknown" is another option.
if not netflix_df["country"].mode().empty:
    mode_country = netflix_df["country"].mode()[0]
    netflix_df["country"] = netflix_df["country"].fillna(mode_country)
else:
    netflix_df["country"] = netflix_df["country"].fillna("Unknown")

# Remove rows missing fields required for the upcoming analyses.
netflix_df.dropna(
    subset=["date_added", "rating", "duration"],
    inplace=True
)

# Remove leading/trailing spaces before converting dates.
netflix_df["date_added"] = pd.to_datetime(
    netflix_df["date_added"].astype(str).str.strip(),
    format="mixed",
    errors="coerce"
)

# Remove any rows whose date could not be parsed.
netflix_df.dropna(subset=["date_added"], inplace=True)

# Feature engineering: year and month when a title was added.
netflix_df["year_added"] = netflix_df["date_added"].dt.year
netflix_df["month_added"] = netflix_df["date_added"].dt.month

print("\n========== MISSING VALUES AFTER CLEANING ==========")
print(netflix_df.isnull().sum())

print("\n========== DATA TYPES AFTER CLEANING ==========")
print(netflix_df.dtypes)

print("\nCleaned dataset shape:", netflix_df.shape)

print("\nInsight:")
print("- Missing director and cast values were replaced with 'Unknown'.")
print("- Missing country values were filled using the most common country.")
print("- Rows missing date_added, rating, or duration were removed.")
print("- date_added was converted to datetime, and year_added/month_added were created.")


# ----------------------------- 3. UNIVARIATE ANALYSIS -----------------------------

sns.set_theme(style="whitegrid")

# 3.1 Movies vs TV Shows
print("\n========== CONTENT TYPE COUNTS ==========")
type_counts = netflix_df["type"].value_counts()
print(type_counts)

plt.figure(figsize=(7, 7))
plt.pie(
    type_counts,
    labels=type_counts.index,
    autopct="%1.1f%%",
    startangle=140,
    colors=["#e60023", "#221f1f"]
)
plt.title("Proportion of Movies vs TV Shows")
plt.ylabel("")
plt.tight_layout()
plt.show()

print("\nInsight:")
print("- Movies make up the larger share of titles in this dataset.")
print("- TV Shows account for a smaller proportion of the content library.")


# 3.2 Content added over time by type
content_over_time = (
    netflix_df.groupby(["year_added", "type"])
    .size()
    .unstack(fill_value=0)
)

print("\n========== CONTENT ADDED OVER TIME ==========")
print(content_over_time)

ax = content_over_time.plot(
    kind="line",
    marker="o",
    figsize=(10, 6)
)
ax.set_title("Content Added to Netflix Over the Years by Type")
ax.set_xlabel("Year Added")
ax.set_ylabel("Number of Titles Added")
ax.legend(title="Content Type")
ax.grid(True)
plt.tight_layout()
plt.show()

print("\nInsight:")
print("- Content additions increased substantially during the late 2010s.")
print("- Movie additions grew more dramatically than TV Show additions.")
print("- TV Show additions also increased, with a comparatively steadier pattern.")
print("- The dataset reflects historical additions, not Netflix's current catalogue.")


# 3.3 Genre analysis
genres = netflix_df.assign(
    genre=netflix_df["listed_in"].str.split(", ")
).explode("genre")

top_genres_counts = (
    genres["genre"]
    .value_counts()
    .reset_index()
)
top_genres_counts.columns = ["genre", "count"]
top_genres_counts_plot = top_genres_counts.head(15)

plt.figure(figsize=(10, 7))
sns.barplot(
    y="genre",
    x="count",
    data=top_genres_counts_plot,
    hue="genre",
    palette="mako",
    legend=False
)
plt.title("Top 15 Genres on Netflix")
plt.xlabel("Count")
plt.ylabel("Genre")
plt.tight_layout()
plt.show()

print("\nInsight:")
print("- The chart identifies the most frequently listed Netflix genres.")
print("- Some titles belong to multiple genres, so counts are genre appearances,")
print("  not necessarily counts of unique titles.")
print("- International Movies, Dramas, and other categories have a strong presence.")


# 3.4 Separate Movies and TV Shows
movies_df = netflix_df[netflix_df["type"] == "Movie"].copy()
tv_shows_df = netflix_df[netflix_df["type"] == "TV Show"].copy()

print("\nNumber of movies:", len(movies_df))
print("Number of TV Shows:", len(tv_shows_df))

# Extract movie runtime in minutes.
movies_df["duration_min"] = pd.to_numeric(
    movies_df["duration"].str.extract(r"(\d+)")[0],
    errors="coerce"
)

# Extract number of seasons from TV Show duration.
tv_shows_df["seasons"] = pd.to_numeric(
    tv_shows_df["duration"].str.extract(r"(\d+)")[0],
    errors="coerce"
)

# Movie duration distribution and TV Show season counts.
fig, axes = plt.subplots(1, 2, figsize=(13, 6))

sns.histplot(
    ax=axes[0],
    data=movies_df,
    x="duration_min",
    bins=50,
    kde=True,
    color="skyblue"
)
axes[0].set_title("Movie Duration")
axes[0].set_xlabel("Duration (minutes)")
axes[0].set_ylabel("Number of Movies")

season_order = sorted(tv_shows_df["seasons"].dropna().unique())

sns.countplot(
    ax=axes[1],
    data=tv_shows_df,
    x="seasons",
    order=season_order,
    hue="seasons",
    palette="rocket",
    legend=False
)
axes[1].set_title("TV Shows by Number of Seasons")
axes[1].set_xlabel("Number of Seasons")
axes[1].set_ylabel("Number of TV Shows")

plt.tight_layout()
plt.show()

print("\nInsight:")
print("- The histogram shows how movie runtimes are distributed.")
print("- The season count plot shows how many TV Shows have each season count.")
print("- Compare the plotted bars to identify the most common season counts.")
print("- TV Shows with fewer seasons are generally more common in this dataset.")


# 3.5 Content rating distribution
rating_order = netflix_df["rating"].value_counts().index

plt.figure(figsize=(11, 6))
sns.countplot(
    x="rating",
    data=netflix_df,
    order=rating_order,
    hue="rating",
    palette="crest",
    legend=False
)
plt.title("Distribution of Content Ratings on Netflix")
plt.xlabel("Rating")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nInsight:")
print("- TV-MA and TV-14 are among the prominent content ratings.")
print("- The rating distribution shows that Netflix has content for different")
print("  audience age groups. Ratings are not a direct measure of content quality.")


# 3.6 Age of content when added to Netflix
netflix_df["age_on_netflix"] = (
    netflix_df["year_added"] - netflix_df["release_year"]
)

content_age = netflix_df[
    netflix_df["age_on_netflix"] >= 0
].copy()

plt.figure(figsize=(10, 6))
sns.histplot(
    data=content_age,
    x="age_on_netflix",
    bins=50,
    kde=True
)
plt.title("Distribution of Content Age When Added to Netflix")
plt.xlabel("Content Age (years)")
plt.ylabel("Number of Titles")
plt.tight_layout()
plt.show()

print("\nInsight:")
print("- A concentration near zero means many titles were added in or near")
print("  their release year.")
print("- The long tail indicates that older titles were also added to Netflix.")
print("- This is consistent with a library containing both newer and older content.")


# ----------------------------- 4. MULTIVARIATE ANALYSIS -----------------------------

# 4.1 Movie duration by top five genres
top_genres = genres["genre"].value_counts().index[:5]

genre_movies = genres[
    (genres["type"] == "Movie") &
    (genres["genre"].isin(top_genres))
].copy()

genre_movies["duration_min"] = pd.to_numeric(
    genre_movies["duration"].str.extract(r"(\d+)")[0],
    errors="coerce"
)

genre_movies.dropna(subset=["duration_min"], inplace=True)

plt.figure(figsize=(11, 6))
sns.boxplot(
    data=genre_movies,
    x="genre",
    y="duration_min",
    hue="genre",
    palette="pastel",
    legend=False
)
plt.xlabel("Genre")
plt.ylabel("Duration (minutes)")
plt.title("Movie Duration Distribution by Top 5 Genres")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

print("\nInsight:")
print("- The boxplot compares movie runtime distributions across the five")
print("  most frequent genres.")
print("- The median line, box size, whiskers, and outliers show differences")
print("  in typical runtime and variation across genres.")
print("- Use the actual box positions to identify which genres have longer")
print("  or more variable runtimes.")


# 4.2 Word cloud from descriptions
description_text = " ".join(
    netflix_df["description"].dropna().astype(str)
)

wordcloud = WordCloud(
    width=1000,
    height=500,
    background_color="black",
    stopwords=STOPWORDS,
    colormap="viridis"
).generate(description_text)

plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Most Common Words in Netflix Content Descriptions", fontsize=16)
plt.tight_layout()
plt.show()

print("\nInsight:")
print("- Larger words occur more frequently in the descriptions.")
print("- The word cloud gives a broad view of recurring terms and themes.")
print("- Word frequency does not indicate importance, sentiment, or causation.")


# ----------------------------- 5. FINAL SUMMARY -----------------------------

print("\n========== PROJECT CONCLUSION ==========")
print("""
1. Content Distribution:
   Movies represent a larger proportion of titles than TV Shows.

2. Content Growth:
   Content additions increased substantially during the late 2010s.

3. Genre Diversity:
   The genre analysis shows a wide range of categories, with some genres
   appearing more frequently than others.

4. Movie Duration:
   Movie runtimes vary, and the boxplot allows comparison across genres.

5. TV Show Seasons:
   The season distribution shows how many TV Shows have different
   numbers of seasons.

6. Content Ratings:
   TV-MA and TV-14 are among the prominent ratings in the dataset.

7. Content Age:
   Netflix includes both recently released titles and older content.

8. Description Analysis:
   The word cloud highlights frequently used terms in title descriptions.

Overall, this project demonstrates data cleaning, feature engineering,
univariate analysis, multivariate analysis, and data visualization using
Python libraries.
""")

print("Netflix EDA completed successfully!")
