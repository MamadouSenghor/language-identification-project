import pandas as pd


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text)
    text = text.strip()
    text = " ".join(text.split())
    return text


def truncate_text(text, max_chars=None):
    if max_chars is None:
        return text
    return text[:max_chars]


def preprocess_dataframe(df, text_column="text", label_column="label", max_chars=None):
    required_cols = {text_column, label_column}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Le DataFrame doit contenir les colonnes '{text_column}' et '{label_column}'."
        )

    df = df.copy()

    df[text_column] = df[text_column].apply(clean_text)
    df[text_column] = df[text_column].apply(lambda x: truncate_text(x, max_chars=max_chars))
    df[label_column] = df[label_column].astype(str)

    df = df.dropna(subset=[text_column, label_column])
    df = df[df[text_column] != ""].copy()

    return df


def preprocess_train_test(
    train_df,
    test_df,
    text_column="text",
    label_column="label",
    max_chars=None
):
    train_df = preprocess_dataframe(
        train_df,
        text_column=text_column,
        label_column=label_column,
        max_chars=max_chars
    )
    test_df = preprocess_dataframe(
        test_df,
        text_column=text_column,
        label_column=label_column,
        max_chars=max_chars
    )

    return train_df, test_df