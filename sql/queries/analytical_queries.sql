-- =============================================================================
-- COMMON ANALYTICAL QUERIES FOR CRYPTOCURRENCY DATA
-- =============================================================================
-- These queries demonstrate how ColumnStore accelerates time-series analytics

USE crypto_mlops;

-- ============ 1. RECENT PRICES FOR ALL COINS ============
-- Use this to get the latest prices for all 10 cryptocurrencies
SELECT
    c.symbol,
    c.coin_name,
    t.full_date,
    ROUND(f.open_price, 2) as open,
    ROUND(f.high_price, 2) as high,
    ROUND(f.low_price, 2) as low,
    ROUND(f.close_price, 2) as close,
    ROUND(f.volume, 0) as volume,
    ROUND(f.daily_return * 100, 2) as daily_return_pct,
    ROUND(f.volatility_30, 4) as volatility
FROM fact_crypto_prices f
JOIN dim_coin c ON f.coin_id = c.coin_id
JOIN dim_time t ON f.time_id = t.time_id
WHERE t.full_date = (
    SELECT MAX(full_date)
    FROM dim_time
)
ORDER BY c.symbol;

-- ============ 2. 30-DAY PERFORMANCE FOR SINGLE COIN ============
-- Get Bitcoin's 30-day performance
SELECT
    t.full_date,
    ROUND(f.close_price, 2) as close_price,
    ROUND(f.daily_return * 100, 2) as daily_return_pct,
    ROUND(f.ma_7, 2) as ma_7,
    ROUND(f.ma_30, 2) as ma_30,
    ROUND(f.volatility_30, 4) as volatility
FROM fact_crypto_prices f
JOIN dim_time t ON f.time_id = t.time_id
WHERE f.coin_id = (SELECT coin_id FROM dim_coin WHERE symbol = 'BTC')
AND t.full_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)
ORDER BY t.full_date DESC;

-- ============ 3. MONTHLY VOLATILITY COMPARISON ============
-- Compare volatility across all coins for the last month
SELECT
    c.symbol,
    YEAR(t.full_date) as year,
    MONTH(t.full_date) as month,
    COUNT(*) as trading_days,
    ROUND(AVG(f.close_price), 2) as avg_price,
    ROUND(MAX(f.high_price), 2) as max_price,
    ROUND(MIN(f.low_price), 2) as min_price,
    ROUND(STD(f.close_price), 2) as price_std_dev,
    ROUND(AVG(f.volatility_30), 4) as avg_volatility,
    ROUND(SUM(f.volume), 0) as total_volume
FROM fact_crypto_prices f
JOIN dim_coin c ON f.coin_id = c.coin_id
JOIN dim_time t ON f.time_id = t.time_id
WHERE t.full_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)
GROUP BY f.coin_id, YEAR(t.full_date), MONTH(t.full_date)
ORDER BY f.coin_id, YEAR(t.full_date) DESC, MONTH(t.full_date) DESC;

-- ============ 4. PRICE RANKINGS (MONTH-OVER-MONTH CHANGE) ============
-- Rank coins by monthly return
SELECT
    c.symbol,
    c.coin_name,
    MONTH(CURDATE()) as month,
    ROUND(
        (
            (SELECT f1.close_price
             FROM fact_crypto_prices f1
             JOIN dim_time t1 ON f1.time_id = t1.time_id
             WHERE f1.coin_id = c.coin_id
             AND t1.full_date = CURDATE()
             ORDER BY t1.full_date DESC
             LIMIT 1) -

            (SELECT f2.close_price
             FROM fact_crypto_prices f2
             JOIN dim_time t2 ON f2.time_id = t2.time_id
             WHERE f2.coin_id = c.coin_id
             AND t2.full_date = DATE_SUB(CURDATE(), INTERVAL 1 MONTH)
             ORDER BY t2.full_date DESC
             LIMIT 1)
        ) /
        (SELECT f2.close_price
         FROM fact_crypto_prices f2
         JOIN dim_time t2 ON f2.time_id = t2.time_id
         WHERE f2.coin_id = c.coin_id
         AND t2.full_date = DATE_SUB(CURDATE(), INTERVAL 1 MONTH)
         ORDER BY t2.full_date DESC
         LIMIT 1) * 100, 2
    ) as monthly_return_pct
FROM dim_coin c
ORDER BY monthly_return_pct DESC;

-- ============ 5. DATA QUALITY CHECK ============
-- Identify missing dates or null values (should return empty result)
SELECT
    c.symbol,
    COUNT(DISTINCT t.full_date) as dates_present,
    (SELECT COUNT(DISTINCT full_date) FROM dim_time
     WHERE full_date >= DATE_SUB(CURDATE(), INTERVAL 1 YEAR)) as expected_dates
FROM fact_crypto_prices f
JOIN dim_coin c ON f.coin_id = c.coin_id
JOIN dim_time t ON f.time_id = t.time_id
WHERE t.full_date >= DATE_SUB(CURDATE(), INTERVAL 1 YEAR)
GROUP BY f.coin_id, c.symbol
HAVING dates_present < expected_dates;

-- ============ 6. FEATURE ENGINEERING CHECK ============
-- Verify engineered features are computed correctly
SELECT
    c.symbol,
    t.full_date,
    ROUND(f.close_price, 2) as close_price,
    ROUND(f.ma_7, 2) as ma_7,
    ROUND(f.ma_30, 2) as ma_30,
    ROUND(f.volatility_30, 4) as volatility,
    ROUND(f.high_low_ratio, 4) as high_low_ratio,
    CASE
        WHEN f.ma_7 IS NULL THEN 'MISSING'
        WHEN f.ma_30 IS NULL THEN 'MISSING'
        WHEN f.volatility_30 IS NULL THEN 'MISSING'
        ELSE 'COMPLETE'
    END as feature_status
FROM fact_crypto_prices f
JOIN dim_coin c ON f.coin_id = c.coin_id
JOIN dim_time t ON f.time_id = t.time_id
WHERE t.full_date >= DATE_SUB(CURDATE(), INTERVAL 7 DAY)
ORDER BY c.symbol, t.full_date DESC;

-- ============ 7. MODEL PREDICTIONS EVALUATION ============
-- Compare model predictions to actual prices
SELECT
    c.symbol,
    m.model_type,
    m.model_version,
    COUNT(*) as predictions,
    ROUND(AVG(m.mae), 4) as avg_mae,
    ROUND(AVG(m.rmse), 4) as avg_rmse,
    ROUND(AVG(m.mape), 4) as avg_mape,
    ROUND(AVG(m.r2_score), 4) as avg_r2
FROM ml_metrics m
JOIN dim_coin c ON m.coin_id = c.coin_id
WHERE m.training_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)
GROUP BY m.coin_id, m.model_type, m.model_version
ORDER BY m.coin_id, m.model_type;

-- ============ 8. COLUMNSTORE PERFORMANCE CHECK ============
-- Monitor ColumnStore compression effectiveness
SELECT
    TABLE_NAME,
    COUNT(*) as segment_count,
    SUM(SEGMENT_SIZE) / (1024*1024) as total_mb,
    ROUND(
        SUM(SEGMENT_SIZE) / SUM(UNCOMPRESSED_SIZE) * 100, 2
    ) as compression_ratio_pct
FROM INFORMATION_SCHEMA.COLUMNSTORE_SEGMENTS
WHERE TABLE_SCHEMA = 'crypto_mlops'
GROUP BY TABLE_NAME;
