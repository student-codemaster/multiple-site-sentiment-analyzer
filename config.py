# config.py
# Fill in your keys and adjust parameters

# Twitter (Tweepy / Twitter v2)
TWITTER_BEARER_TOKEN = "YOUR_TWITTER_BEARER_TOKEN"

# Reddit (PRAW)
REDDIT_CLIENT_ID = "YOUR_REDDIT_CLIENT_ID"
REDDIT_CLIENT_SECRET = "YOUR_REDDIT_CLIENT_SECRET"
REDDIT_USER_AGENT = "sentiment_project_by_ashoka"

# YouTube (Google API)
YOUTUBE_API_KEY = "YOUR_YOUTUBE_API_KEY"

# Facebook / Instagram - Graph API placeholders
FACEBOOK_APP_ID = ""
FACEBOOK_APP_SECRET = ""
IG_USER_ACCESS_TOKEN = ""

# General
DATA_DIR = "data"
RESULTS_DIR = "results"
RANDOM_STATE = 42

# Model & training
BERT_MODEL_NAME = "bert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
