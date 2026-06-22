N_LEVELS = 10

SIGNAL_TYPES = ["trade", "cancel", "submit"]
SIGNAL_IDX = {"trade": 0, "cancel": 1, "submit": 2}

# LEGACY (src/run_pipeline.py path only). The v4 engine defines its own bucket
# set in src/v4/data.py (BUCKETS = 1min/5min/30min/1d) and does not import these.
BUCKET_SIZES = ["1min", "5min", "10min", "15min", "30min", "1d"]
BUCKET_MINUTES = {
    "1min": 1, "5min": 5, "10min": 10, "15min": 15, "30min": 30, "1d": None,
}

MARKET_OPEN_SEC = 34200    # 9:30 AM
MARKET_CLOSE_SEC = 57600   # 4:00 PM
OPEN_END_SEC = 37800       # 10:30 AM
CLOSE_START_SEC = 54000    # 3:00 PM

EVENT_SUBMISSION = 1
EVENT_CANCEL_PARTIAL = 2
EVENT_CANCEL_FULL = 3
EVENT_EXEC_VISIBLE = 4
EVENT_EXEC_HIDDEN = 5

TRADE_EVENTS = (4, 5)
CANCEL_EVENTS = (2, 3)
SUBMIT_EVENTS = (1,)

# LEGACY standardization/split constants — consumed ONLY by the src/run_pipeline.py
# path (src/data/standardize.py rolling z-score, src/data/split.py fixed-date split).
# The v4 engine does NOT use any of these: it standardizes with a static
# training-period mean/std per level (src/v4/data.py) and derives its 60/20/20
# calendar split cutoffs dynamically from target_date (src/v4/data.py defines its
# own SPLIT_RATIOS; see run_manifest.json for the actual cutoffs). Do not infer the
# v4 split or window from these values.
ZSCORE_WINDOW_DEFAULT = 5
ZSCORE_WINDOW_ROBUST = 20

SPLIT_TRAIN_END = "2023-06-30"
SPLIT_VAL_END = "2024-03-31"
SPLIT_RATIOS = (0.6, 0.2, 0.2)
