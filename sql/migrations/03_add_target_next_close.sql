USE crypto_mlops;

ALTER TABLE fact_crypto_prices
    ADD COLUMN IF NOT EXISTS target_next_close DOUBLE
    COMMENT "Next available close price for supervised prediction";

ALTER TABLE stg_crypto_processed
    ADD COLUMN IF NOT EXISTS target_next_close DOUBLE;
