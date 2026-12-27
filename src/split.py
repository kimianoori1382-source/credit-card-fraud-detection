def temporal_split(df):
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

    split_index = (4 * len(df)) // 5

    while (
        split_index > 0
        and split_index < len(df)
        and df.iloc[split_index - 1]["Time"] == df.iloc[split_index]["Time"]
    ):
        split_index -= 1

    train = df.iloc[:split_index]
    test = df.iloc[split_index:]

    return train, test