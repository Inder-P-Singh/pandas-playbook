
import pandas as pd


def clean_city_names(df):
    """Clean city names by removing extra spaces and normalizing case."""
    df = df.copy()

    df["city"] = df["city"].astype("string").str.strip().str.lower()

    # Convert empty strings and whitespace-only values to missing values
    df["city"] = df["city"].replace(r"^\s*$", pd.NA, regex=True)

    return df


if __name__ == "__main__":
    data = {
        "city": [" Tunis ", "SOUSSE", " Monastir ", "", None, "   "]
    }

    df = pd.DataFrame(data)
    cleaned_df = clean_city_names(df)

    print("Cleaned city names:")
    print(cleaned_df.to_string(index=False))
