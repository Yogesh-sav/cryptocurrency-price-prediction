-- =============================================================================
-- INDEXES FOR TIME-SERIES QUERIES
-- =============================================================================
-- These indexes optimize common analytical queries on ColumnStore tables

USE crypto_mlops;

-- Indexes on fact table for common filters
ALTER TABLE fact_crypto_prices ADD INDEX idx_coin_time (coin_id, time_id);
ALTER TABLE fact_crypto_prices ADD INDEX idx_time_coin (time_id, coin_id);
ALTER TABLE fact_crypto_prices ADD INDEX idx_created_at (created_at);

-- Covering indexes for common aggregation queries
ALTER TABLE fact_crypto_prices ADD INDEX idx_coin_close (coin_id, close_price);
ALTER TABLE fact_crypto_prices ADD INDEX idx_coin_volatility (coin_id, volatility_30);

-- Index for data quality checks
ALTER TABLE fact_crypto_prices ADD INDEX idx_null_checks (
    coin_id,
    time_id,
    close_price
);

-- =============================================================================
-- PARTITION STRATEGY (Optional - for very large tables 100M+ rows)
-- =============================================================================
-- Uncomment below to partition fact table by month
-- This improves query performance for large historical datasets
--
-- ALTER TABLE fact_crypto_prices
-- PARTITION BY RANGE(YEAR(created_at) * 100 + MONTH(created_at)) (
--     PARTITION p202201 VALUES LESS THAN (202202),
--     PARTITION p202202 VALUES LESS THAN (202203),
--     -- ... add more partitions as needed
--     PARTITION p999999 VALUES LESS THAN MAXVALUE
-- );

-- =============================================================================
-- COLUMNSTORE MONITOR SETTINGS
-- =============================================================================

-- Monitor ColumnStore file sizes and compression
SELECT
    OBJECT_ID as file_id,
    LOGICAL_OBJECT_ID as logical_id,
    SEGMENT_ID as segment,
    BLOCK_OFFSET as offset,
    BLOCK_SIZE / (1024*1024) as block_mb,
    COMPRESSION_TYPE as compression
FROM INFORMATION_SCHEMA.COLUMNSTORE_FILES
WHERE SCHEMA_NAME = 'crypto_mlops'
LIMIT 10;

-- Check segment statistics
SELECT
    TABLE_NAME,
    COUNT(*) as total_segments,
    SUM(SEGMENT_SIZE) / (1024*1024) as total_mb
FROM INFORMATION_SCHEMA.COLUMNSTORE_SEGMENTS
WHERE TABLE_SCHEMA = 'crypto_mlops'
GROUP BY TABLE_NAME;
